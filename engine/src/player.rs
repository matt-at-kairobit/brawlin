//! The player that learned its choices: a port of brawlin/learned.py. It scores every
//! sensible way to go on with a small network, and follows rules for where cards stand.

use crate::cards::{keyword, tribe, Cards, Kind};
use crate::chance::Luck;
use crate::fight::SLOTS;
use crate::places::{arrange, Standing};
use crate::placing::NOBODY_HERE;
use crate::rate::{Around, Meaning, Rate, Unit};
use crate::shop::{Act, Id, Marks, Move, Shop, Zone, NO_CARD};

const KINDS: usize = 10;
const TRIBES: usize = 25; // those of catalog.py without Neutral and None
const ALL_TRIBES: usize = 27;
const KEYWORDS: usize = 17;
pub const STATE: usize = 24 + TRIBES;
const SEEN: usize = 9;
const FACTS: usize = KINDS + 4 + 2 * SEEN + 2; // then what the card is like
pub const OPTION: usize = FACTS + 2 + TRIBES + KEYWORDS;
pub const BAGS: usize = 5;
const HAND: usize = 4;
const KEEPS_BEST: i64 = 8;

/// In the order of KINDS in learned.py.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Way {
    EndTurn,
    Lock,
    Roll,
    Sell,
    Cast,
    Buy,
    Keep,
    Play,
    Pick,
    Skip,
}

/// A card as the player sees it.
#[derive(Clone, Copy, Debug)]
struct Seen {
    id: Id,
    card: usize,
    zone: Zone,
    slot: usize,
    attack: i64,
    health: i64,
    counter: i64,
    tribes: u32,
    marks: Marks,
}

impl Seen {
    fn unit(&self) -> Unit {
        let slot = (self.zone == Zone::Character).then_some(self.slot);
        let (attack, health) = (self.attack.max(0), self.health.max(0));
        Unit {
            card: self.card,
            attack,
            health,
            tribes: self.tribes,
            slot,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Choice {
    pub way: Way,
    pub step: Move,
    card: Option<Seen>,
    target: Option<Seen>,
}

impl Choice {
    /// The card it is about, and its target.
    pub fn about(&self) -> [Option<Id>; 2] {
        [self.card, self.target].map(|seen| seen.map(|card| card.id))
    }
}

/// What a decision is made from.
pub struct View {
    pub state: [f32; STATE],
    pub bags: [Vec<usize>; BAGS],
    pub options: Vec<[f32; OPTION]>,
    pub cards: Vec<usize>,
    pub targets: Vec<usize>,
}

/// The cards on the table, by zone and in the order of their slots.
struct Table {
    board: Vec<Seen>,
    hand: Vec<Seen>, // only characters
    hand_taken: [bool; HAND],
    treasures: Vec<Seen>,
    offers: Vec<Seen>,
    all: Vec<Seen>,
    units: Vec<Unit>,
    /// Strength of a typical card on the board.
    usual: f64,
    strength: f64,
    around: Around,
}

/// Weights in rows: one for every input.
pub struct Layer {
    width: usize,
    pub weights: Vec<f32>,
}

impl Layer {
    /// The next table of these.
    pub fn take(from: &mut &[f32], rows: usize, width: usize) -> Layer {
        let (now, later) = from.split_at(rows * width);
        *from = later;
        Layer {
            width,
            weights: now.to_vec(),
        }
    }

    fn row(&self, input: usize) -> &[f32] {
        &self.weights[input * self.width..][..self.width]
    }

    /// What every row of this comes to in `next`, whose inputs for it start `at`.
    fn through(&self, next: &Layer, at: usize) -> Layer {
        let mut weights = vec![0.0; self.weights.len() / self.width * next.width];
        let rows = self.weights.chunks_exact(self.width);
        for (row, out) in rows.zip(weights.chunks_exact_mut(next.width)) {
            for (input, &value) in row.iter().enumerate() {
                next.add(at + input, value, out);
            }
        }
        Layer {
            width: next.width,
            weights,
        }
    }

    pub fn add(&self, input: usize, value: f32, out: &mut [f32]) {
        if value != 0.0 {
            for (out, weight) in out.iter_mut().zip(self.row(input)) {
                *out += value * weight;
            }
        }
    }
}

struct Network {
    cards: Layer,
    // What each card adds to the first layer: in each bag, as the card and as the target.
    in_bags: Vec<Layer>,
    as_card: Layer,
    as_target: Layer,
    state: Layer,
    option: Layer,
    second: Layer,
    second_bias: Vec<f32>,
    score: Vec<f32>,
    direct: Vec<f32>,
}

/// Widths of the network: how many cards it knows, the numbers for each, and its layers.
#[derive(Clone, Copy)]
pub struct Sizes {
    pub vocabulary: usize,
    pub embedding: usize,
    pub first: usize,
    pub second: usize,
}

impl Network {
    fn new(sizes: Sizes, mut weights: &[f32]) -> Network {
        let Sizes {
            vocabulary,
            embedding,
            first,
            second,
        } = sizes;
        let mut take = |rows, width| Layer::take(&mut weights, rows, width);
        let cards = take(vocabulary, embedding);
        let state = take(STATE + BAGS * embedding, first);
        let option = take(OPTION + 3 * embedding, first);
        let network = Network {
            in_bags: (0..BAGS)
                .map(|bag| cards.through(&state, STATE + bag * embedding))
                .collect(),
            as_card: cards.through(&option, OPTION),
            as_target: cards.through(&option, OPTION + embedding),
            cards,
            state,
            option,
            second: take(first, second),
            second_bias: take(1, second).weights,
            score: take(second, 1).weights,
            direct: take(OPTION, 1).weights,
        };
        assert!(weights.is_empty(), "weights left over");
        network
    }

    fn scores(&self, view: &View) -> Vec<f32> {
        let embedding = self.cards.width;
        let mut board = vec![0.0; embedding];
        view.bags[0]
            .iter()
            .for_each(|&card| self.cards.add(card, 1.0, &mut board));
        let mut base = vec![0.0; self.state.width];
        for (input, &value) in view.state.iter().enumerate() {
            self.state.add(input, value, &mut base);
        }
        for (bag, adds) in view.bags.iter().zip(&self.in_bags) {
            bag.iter().for_each(|&card| adds.add(card, 1.0, &mut base));
        }
        let score = |((row, &card), &target): ((&[f32; OPTION], &usize), &usize)| {
            let mut first = base.clone();
            for (input, &value) in row.iter().enumerate() {
                self.option.add(input, value, &mut first);
            }
            self.as_card.add(card, 1.0, &mut first);
            self.as_target.add(target, 1.0, &mut first);
            for (at, (card, board)) in self.cards.row(card).iter().zip(&board).enumerate() {
                self.option
                    .add(OPTION + 2 * embedding + at, card * board, &mut first);
            }
            let mut second = self.second_bias.clone();
            for (input, &value) in first.iter().enumerate() {
                self.second.add(input, value.max(0.0), &mut second);
            }
            let end = second
                .iter()
                .zip(&self.score)
                .map(|(value, by)| value.max(0.0) * by);
            let direct = row.iter().zip(&self.direct).map(|(value, by)| value * by);
            end.sum::<f32>() + direct.sum::<f32>()
        };
        view.options
            .iter()
            .zip(&view.cards)
            .zip(&view.targets)
            .map(score)
            .collect()
    }
}

fn chances(scores: &[f32]) -> Vec<f32> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let raised: Vec<f32> = scores.iter().map(|score| (score - top).exp()).collect();
    let sum: f32 = raised.iter().sum();
    raised.into_iter().map(|chance| chance / sum).collect()
}

/// The first of the highest.
fn highest(values: impl Iterator<Item = f32>) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for (at, value) in values.enumerate() {
        if value > best.1 {
            best = (at, value);
        }
    }
    best.0
}

/// Keeps huge numbers from drowning out the rest.
fn tame(value: f64) -> f64 {
    value.abs().ln_1p().copysign(value)
}

/// Everything that players share: it never changes, so any number can use it at once.
pub struct Mind<'a> {
    cards: &'a Cards,
    meanings: Vec<Meaning>,
    network: Network,
}

/// What a player remembers from move to move, within a round.
#[derive(Clone, Default, Debug)]
pub struct Turn {
    round: i64,
    /// Only places are left to change.
    ending: bool,
    /// Moved from the hand to the board.
    played: Vec<Id>,
    /// Where everyone should stand.
    places: Vec<(usize, Id)>,
    /// Places tried.
    arranged: Vec<(usize, Id)>,
}

impl Turn {
    /// Nothing is left to decide this round, or no time for it: only for putting everyone
    /// in their place, a lock and the end.
    pub fn is_ending(&self, shop: &Shop) -> bool {
        let ending = self.round == shop.round && self.ending;
        let short = || shop.moves_left <= shop.in_zone(Zone::Character).len() as i64 + 2;
        shop.picks.is_empty() && (ending || short())
    }

    /// Everyone is to stand here, and not where the rules say: for every slot a character
    /// by its place among those on the board, or nobody, as in placing.rs.
    pub fn place(&mut self, shop: &Shop, layout: &[i64; SLOTS]) {
        // In the order of the cards. That of `in_zone` is by slot.
        let here = shop.items.iter().filter(|i| i.zone == Zone::Character);
        let board: Vec<Id> = here.map(|item| item.id).collect();
        let slots = layout.iter().enumerate();
        let places: Vec<(usize, Id)> = slots
            .filter(|(_, &who)| who != NOBODY_HERE)
            .map(|(slot, &who)| (slot, board[who as usize]))
            .collect();
        let all = |id| places.iter().any(|&(_, placed)| placed == id);
        assert!(
            places.len() == board.len() && board.iter().all(|&id| all(id)),
            "someone is missing"
        );
        self.begin(shop);
        self.places = places;
        self.arranged.clear();
    }

    /// Forgets an earlier round.
    fn begin(&mut self, shop: &Shop) {
        if self.round != shop.round {
            *self = Turn {
                round: shop.round,
                ..Turn::default()
            };
        }
    }

    /// The same turn after this choice, for someone who plays it out.
    pub fn follow(&self, round: i64, choice: &Choice) -> Turn {
        let mut played = if self.round == round {
            self.played.clone()
        } else {
            vec![]
        };
        if choice.way == Way::Play {
            played.push(choice.step.item);
        }
        Turn {
            round,
            ending: choice.way == Way::EndTurn,
            played,
            ..Turn::default()
        }
    }
}

/// A decision before it is made.
pub struct Thought {
    pub choices: Vec<Choice>,
    pub view: View,
    pub scores: Vec<f32>,
    pub chances: Vec<f32>,
}

impl Thought {
    /// The likeliest of the likeliest way: selling can be likely while no single sale is,
    /// as there are many to choose from.
    pub fn favourite(&self) -> usize {
        let mut ways = [0.0; KINDS];
        for (choice, chance) in self.choices.iter().zip(&self.chances) {
            ways[choice.way as usize] += chance;
        }
        let way = highest(ways.into_iter());
        let of_way = self.choices.iter().zip(&self.chances);
        highest(of_way.map(|(c, chance)| if c.way as usize == way { *chance } else { 0.0 }))
    }
}

impl<'a> Mind<'a> {
    pub fn new(cards: &'a Cards, meanings: Vec<Meaning>, sizes: Sizes, weights: &[f32]) -> Self {
        assert!(
            meanings.len() == cards.all.len(),
            "not a meaning for every card"
        );
        assert!(
            meanings.iter().all(|m| m.number < sizes.vocabulary),
            "an unknown card"
        );
        Mind {
            cards,
            meanings,
            network: Network::new(sizes, weights),
        }
    }

    fn rate(&self) -> Rate<'_> {
        Rate {
            cards: self.cards,
            meanings: &self.meanings,
        }
    }

    /// The best move. Nothing to choose from is a mistake of the caller.
    pub fn choose(&self, turn: &mut Turn, shop: &Shop) -> Move {
        if turn.is_ending(shop) {
            turn.begin(shop);
            turn.ending = true;
            return self.end(turn, shop);
        }
        let thought = self.think(turn, shop);
        let best = thought.favourite();
        self.take(turn, shop, &thought.choices[best])
    }

    /// Any option, by chance: the likelier it finds one, the more often.
    pub fn wander(&self, turn: &mut Turn, shop: &Shop, luck: &mut Luck) -> Move {
        const PARTS: usize = 1 << 24;
        let thought = self.think(turn, shop);
        let mut left = luck.pick(PARTS) as f32 / PARTS as f32;
        let found = thought.chances.iter().position(|chance| {
            left -= chance;
            left < 0.0
        });
        let chosen = found.unwrap_or_else(|| thought.favourite());
        self.take(turn, shop, &thought.choices[chosen])
    }

    /// The move for a choice, which the turn then remembers.
    pub fn take(&self, turn: &mut Turn, shop: &Shop, choice: &Choice) -> Move {
        turn.begin(shop);
        match choice.way {
            Way::EndTurn => {
                turn.ending = true;
                self.end(turn, shop)
            }
            Way::Play => {
                turn.played.push(choice.step.item);
                choice.step
            }
            _ => choice.step,
        }
    }

    pub fn think(&self, turn: &Turn, shop: &Shop) -> Thought {
        let table = self.table(shop);
        let mut choices = self.choices(shop, &table);
        // What happened in an earlier round does not count.
        let played: &[Id] = if turn.round == shop.round {
            &turn.played
        } else {
            &[]
        };
        choices.retain(|choice| {
            let again = choice.way == Way::Play && played.contains(&choice.step.item);
            !again && !self.wasteful(choice, shop, &table)
        });
        let view = self.view(shop, &table, &choices);
        let scores = self.network.scores(&view);
        let chances = chances(&scores);
        Thought {
            choices,
            view,
            scores,
            chances,
        }
    }

    fn table(&self, shop: &Shop) -> Table {
        let all: Vec<Seen> = shop
            .items
            .iter()
            .zip(shop.stats())
            .map(|(item, (attack, health))| Seen {
                id: item.id,
                card: item.card,
                zone: item.zone,
                slot: item.slot,
                attack,
                health,
                counter: item.counter,
                tribes: shop.tribes(item),
                marks: shop.marks(item),
            })
            .collect();
        let zone = |zone| {
            let mut found: Vec<Seen> = all.iter().filter(|c| c.zone == zone).copied().collect();
            found.sort_by_key(|card| card.slot);
            // If two share a slot, the later one counts, as in Shop::in_zone.
            found.reverse();
            found.dedup_by_key(|card| card.slot);
            found.reverse();
            found
        };
        let (board, mut hand) = (zone(Zone::Character), zone(Zone::Hand));
        let mut hand_taken = [false; HAND];
        hand.iter().for_each(|card| hand_taken[card.slot] = true);
        hand.retain(|card| self.is(card, Kind::Character));
        let units: Vec<Unit> = board.iter().map(Seen::unit).collect();
        let strength = self.rate().strength(&units);
        let treasures = zone(Zone::Treasure);
        Table {
            around: Around {
                health: shop.health,
                treasures: treasures.len() as i64,
            },
            board,
            hand,
            hand_taken,
            treasures,
            offers: zone(Zone::Shop),
            all,
            units,
            usual: strength / SLOTS as f64 + 5.0,
            strength,
        }
    }

    fn is(&self, card: &Seen, kind: Kind) -> bool {
        self.cards.all[card.card].kind == kind
    }

    // The ways to go on

    /// The legal moves, without those that come to the same or lead nowhere.
    fn choices(&self, shop: &Shop, table: &Table) -> Vec<Choice> {
        let find = |id: Id| table.all.iter().find(|card| card.id == id).copied();
        let mut found = Vec::with_capacity(32);
        let mut placed: Vec<(bool, Seen)> = vec![];
        for step in shop.moves() {
            let way = match step.act {
                Act::Buy | Act::Play => {
                    if placed.last().is_none_or(|(_, card)| card.id != step.item) {
                        let card = find(step.item).expect("a card on the table");
                        placed.push((step.act == Act::Buy, card));
                    }
                    continue;
                }
                Act::Reposition => continue,
                Act::Lock if shop.locked => continue,
                Act::EndTurn => Way::EndTurn,
                Act::Lock => Way::Lock,
                Act::Roll => Way::Roll,
                Act::Sell => Way::Sell,
                Act::Cast => Way::Cast,
                Act::Skip => Way::Skip,
                Act::Pick => Way::Pick,
            };
            let card = match way {
                Way::Pick => Some(self.offered(shop.picks[0].options[step.item as usize])),
                _ => find(step.item),
            };
            found.push(Choice {
                way,
                step,
                card,
                target: find(step.target),
            });
        }
        let room = table.board.len() < SLOTS;
        let free = table.hand_taken.iter().position(|&taken| !taken);
        for (buys, card) in placed {
            let triple = card.marks.triple;
            let (act, way) = if buys {
                (Act::Buy, Way::Buy)
            } else {
                (Act::Play, Way::Play)
            };
            let to = |zone, slot| Move {
                act,
                item: card.id,
                zone,
                slot,
                target: NO_CARD,
            };
            let mut add = |way, step, target| {
                found.push(Choice {
                    way,
                    step,
                    card: Some(card),
                    target,
                });
            };
            if room || triple {
                let (zone, slot) = match self.free_place(&card, table) {
                    Some(slot) => (Zone::Character, slot),
                    // Into the hand. If that is full too, the three merge there.
                    None => (Zone::Hand, free.unwrap_or(0)),
                };
                add(way, to(zone, slot), None);
            } else if !buys {
                for other in &table.board {
                    add(way, to(Zone::Character, other.slot), Some(*other));
                }
            }
            if let (true, Some(slot), false) = (buys, free, triple) {
                add(Way::Keep, to(Zone::Hand, slot), None);
            }
        }
        found
    }

    /// Something to pick, which has no place on the table yet.
    fn offered(&self, card: usize) -> Seen {
        let marks = Marks {
            cost: 0,
            movable: true,
            pair: false,
            triple: false,
        };
        let tribes = self.cards.all[card].tribes;
        let (zone, slot, counter) = (Zone::None, 0, 0);
        Seen {
            id: NO_CARD,
            card,
            zone,
            slot,
            attack: 0,
            health: 0,
            counter,
            tribes,
            marks,
        }
    }

    fn free_place(&self, card: &Seen, table: &Table) -> Option<usize> {
        let support = self.cards.all[card.card].keywords & keyword::SUPPORT != 0;
        let hides = support || self.meanings[card.card].fragile;
        let order = if hides {
            [5, 4, 6, 0, 1, 2, 3]
        } else {
            [0, 1, 2, 3, 5, 4, 6]
        };
        order
            .into_iter()
            .find(|&slot| !table.board.iter().any(|other| other.slot == slot))
    }

    /// Selling the strongest character late in the game, or transforming one into
    /// something that is probably worse.
    fn wasteful(&self, choice: &Choice, shop: &Shop, table: &Table) -> bool {
        match (choice.way, &choice.card, &choice.target) {
            (Way::Sell, Some(card), _) => {
                if shop.round < KEEPS_BEST || card.zone != Zone::Character {
                    return false;
                }
                let mut best = (NO_CARD, f64::NEG_INFINITY);
                for (other, unit) in table.board.iter().zip(&table.units) {
                    let strength = self.rate().character(unit, 0);
                    if strength > best.1 {
                        best = (other.id, strength);
                    }
                }
                table.board.len() > 1 && card.id == best.0
            }
            (Way::Cast, Some(card), Some(target)) if self.meanings[card.card].transforms => self
                .transform_gain(card, target, table)
                .is_some_and(|gain| gain <= 0.0),
            _ => false,
        }
    }

    fn transform_gain(&self, spell: &Seen, target: &Seen, table: &Table) -> Option<f64> {
        let others = table.board.iter().filter(|card| card.id != target.id);
        let others = others.fold(0, |all, card| all | card.tribes);
        self.rate()
            .transform_gain(spell.card, &target.unit(), others, table.around)
    }

    // What the network sees

    /// Strength a choice adds, as far as we can tell.
    fn gain(&self, choice: &Choice, table: &Table) -> f64 {
        let Some(card) = &choice.card else {
            return 0.0;
        };
        let (rate, units) = (self.rate(), &table.units[..]);
        let alone = |card: &Seen| rate.character(&card.unit(), 0);
        match (self.cards.all[card.card].kind, choice.way, &choice.target) {
            (Kind::Treasure, Way::Pick, Some(old)) => rate.trade(units, card.card, old.card),
            (Kind::Treasure, Way::Pick, None) => rate.gain(units, &card.unit()),
            (Kind::Spell, Way::Cast, target) => {
                let unit = target.map(|target| target.unit());
                let known = rate.spell_gain(card.card, units, unit.as_ref());
                let known = known.or_else(|| match target {
                    Some(target) if self.meanings[card.card].transforms => {
                        self.transform_gain(card, target, table)
                    }
                    _ => None,
                });
                known.unwrap_or(0.0)
            }
            (Kind::Character, Way::Sell, _) => -alone(card),
            (Kind::Character, _, Some(target)) => alone(card) - alone(target),
            (Kind::Character, _, None) => rate.gain(units, &card.unit()),
            _ => 0.0,
        }
    }

    /// What a view shows without its options, for a judge.
    pub fn glance(&self, shop: &Shop) -> ([f32; STATE], [Vec<usize>; BAGS]) {
        let table = self.table(shop);
        let choices = self.choices(shop, &table);
        let gains = self.gains(&table, &choices);
        let state = self.state(shop, &table, &choices, &gains, &self.facts(shop, &table));
        (state, self.bags(shop, &table))
    }

    fn gains(&self, table: &Table, choices: &[Choice]) -> Vec<f64> {
        let mut gains: Vec<f64> = Vec::with_capacity(choices.len());
        for (at, choice) in choices.iter().enumerate() {
            // Keeping comes right after buying the same card.
            let gain = match (choice.way, at.checked_sub(1).map(|last| &choices[last])) {
                (Way::Keep, Some(last))
                    if last.way == Way::Buy && last.step.item == choice.step.item =>
                {
                    gains[at - 1]
                }
                _ => tame(self.gain(choice, table) / table.usual),
            };
            gains.push(gain);
        }
        gains
    }

    fn facts(&self, shop: &Shop, table: &Table) -> Facts {
        let owned = || table.board.iter().chain(&table.hand);
        let mut copies: Vec<(usize, i64)> = vec![]; // by name
        for card in owned()
            .map(|c| &self.cards.all[c.card])
            .filter(|card| !card.golden)
        {
            match copies.iter_mut().find(|(same, _)| *same == card.same) {
                Some(known) => known.1 += 1,
                None => copies.push((card.same, 1)),
            }
        }
        let mut tribes = [0; ALL_TRIBES];
        for card in &table.board {
            each_bit(card.tribes, |tribe| tribes[tribe] += 1);
        }
        Facts {
            gold: shop.gold,
            usual: table.usual,
            copies,
            tribes,
        }
    }

    fn name(&self, card: &Seen) -> usize {
        self.meanings[card.card].number
    }

    fn bags(&self, shop: &Shop, table: &Table) -> [Vec<usize>; BAGS] {
        let names = |cards: &[Seen]| cards.iter().map(|card| self.name(card)).collect();
        let hero = shop.hero.map(|hero| self.meanings[hero].number);
        [
            names(&table.board),
            names(&table.hand),
            names(&table.treasures),
            names(&table.offers),
            hero.into_iter().collect(),
        ]
    }

    fn view(&self, shop: &Shop, table: &Table, choices: &[Choice]) -> View {
        let (gains, facts) = (self.gains(table, choices), self.facts(shop, table));
        let options = choices.iter().zip(&gains);
        let options = options
            .map(|(choice, &gain)| self.option(choice, gain, &facts))
            .collect();
        let number = |card: &Option<Seen>| card.as_ref().map_or(0, |card| self.name(card));
        View {
            state: self.state(shop, table, choices, &gains, &facts),
            bags: self.bags(shop, table),
            options,
            cards: choices.iter().map(|choice| number(&choice.card)).collect(),
            targets: choices
                .iter()
                .map(|choice| number(&choice.target))
                .collect(),
        }
    }

    fn state(
        &self,
        shop: &Shop,
        table: &Table,
        choices: &[Choice],
        gains: &[f64],
        facts: &Facts,
    ) -> [f32; STATE] {
        let offers = || {
            table
                .offers
                .iter()
                .filter(|card| self.is(card, Kind::Character))
        };
        let marks = || offers().map(|card| card.marks);
        let any = |found: bool| found as i64 as f64;
        let part = |number: usize, of: f64| number as f64 / of;
        let (board, hand) = (table.board.len(), table.hand.len());
        let buying = choices.iter().zip(gains);
        let buying = buying.filter(|(c, _)| matches!(c.way, Way::Buy | Way::Keep));
        let golden = table
            .board
            .iter()
            .filter(|card| self.cards.all[card.card].golden);
        let pairs = facts.copies.iter().filter(|(_, count)| *count > 1);
        let numbers = [
            1.0,
            shop.round as f64 / 15.0,
            shop.gold as f64 / 12.0,
            shop.level as f64 / 6.0,
            shop.xp as f64 / 3.0,
            shop.health.max(0) as f64 / 40.0,
            any(shop.health <= 10),
            part(board, 7.0),
            any(board == SLOTS),
            part(hand, 4.0),
            any(hand == HAND),
            part(table.treasures.len(), 3.0),
            any(shop.locked),
            any(!shop.picks.is_empty()),
            part(offers().count(), 5.0),
            part(marks().filter(|marks| marks.cost <= shop.gold).count(), 5.0),
            marks().map(|marks| marks.cost).min().unwrap_or(0) as f64 / 6.0,
            any(marks().any(|marks| marks.triple)),
            any(marks().any(|marks| marks.pair)),
            any(marks().any(|marks| marks.triple && marks.cost > shop.gold)),
            buying
                .map(|(_, &gain)| gain)
                .reduce(f64::max)
                .unwrap_or(0.0),
            tame(table.strength / 100.0),
            part(golden.count(), 7.0),
            part(pairs.count(), 3.0),
        ];
        let mut state = [0.0; STATE];
        let tribes = facts.tribes[..TRIBES]
            .iter()
            .map(|&count| count as f64 / 7.0);
        for (out, number) in state.iter_mut().zip(numbers.into_iter().chain(tribes)) {
            *out = number as f32;
        }
        state
    }

    fn option(&self, choice: &Choice, gain: f64, facts: &Facts) -> [f32; OPTION] {
        let mut row = [0.0; OPTION];
        row[choice.way as usize] = 1.0;
        let paid = matches!(choice.way, Way::Buy | Way::Keep | Way::Cast);
        let cost = match &choice.card {
            Some(card) if paid => card.marks.cost,
            _ => (choice.way == Way::Roll) as i64,
        };
        row[KINDS] = (cost as f64 / 6.0) as f32;
        row[KINDS + 1] = ((facts.gold - cost) as f64 / 12.0) as f32;
        row[KINDS + 2] = (paid && cost == facts.gold) as i64 as f32;
        row[KINDS + 3] = gain as f32;
        for (at, card) in [&choice.card, &choice.target].into_iter().enumerate() {
            if let Some(card) = card {
                row[KINDS + 4 + at * SEEN..][..SEEN].copy_from_slice(&self.seen(card, facts));
            }
        }
        let Some(card) = &choice.card else {
            return row;
        };
        row[FACTS - 2] = card.marks.pair as i64 as f32;
        row[FACTS - 1] = card.marks.triple as i64 as f32;
        let here = (card.zone == Zone::Character) as i64;
        let (mut shared, mut known) = (None, None);
        each_bit(card.tribes, |tribe| {
            shared = shared.max(Some(facts.tribes[tribe] - here));
        });
        each_bit(card.tribes & !(tribe::GOOD | tribe::EVIL), |tribe| {
            known = known.max(Some(facts.tribes[tribe]));
        });
        row[FACTS] = (shared.unwrap_or(0) as f64 / 7.0) as f32;
        row[FACTS + 1] = (known.unwrap_or(0) as f64 / 7.0) as f32;
        let traits = &self.cards.all[card.card];
        let (tribes, words) = row[FACTS + 2..].split_at_mut(TRIBES);
        each_bit(traits.tribes & ((1 << TRIBES) - 1), |tribe| {
            tribes[tribe] = 1.0
        });
        each_bit(traits.keywords, |word| words[word] = 1.0);
        row
    }

    /// What matters of a card, whatever is done with it.
    fn seen(&self, card: &Seen, facts: &Facts) -> [f32; SEEN] {
        let known = &self.cards.all[card.card];
        let (attack, health) = (card.attack.max(0), card.health.max(0));
        let points = attack + health;
        let more = points - known.attack - known.health;
        let copies = facts.copies.iter().find(|(same, _)| *same == known.same);
        [
            known.level as f64 / 6.0,
            (attack as f64).ln_1p() / 4.0,
            (health as f64).ln_1p() / 4.0,
            tame(points as f64 / facts.usual),
            tame(more as f64 / facts.usual),
            known.golden as i64 as f64,
            copies.map_or(0, |found| found.1) as f64 / 2.0,
            (card.zone == Zone::Character) as i64 as f64,
            card.counter as f64 / 5.0,
        ]
        .map(|number| number as f32)
    }

    // The end of the turn

    /// Everyone to their place, and then the fight.
    fn end(&self, turn: &mut Turn, shop: &Shop) -> Move {
        let board = shop.in_zone(Zone::Character);
        let here = |id: &Id| turn.places.iter().any(|(_, known)| known == id);
        if turn.places.len() != board.len() || !board.iter().all(here) {
            let shown = shop.stats();
            let units = board.iter().map(|&id| {
                let at = shop
                    .items
                    .iter()
                    .position(|item| item.id == id)
                    .expect("a card");
                let (item, (attack, health)) = (&shop.items[at], shown[at]);
                let (card, tribes, slot) = (item.card, shop.tribes(item), item.slot);
                Standing {
                    card,
                    attack,
                    health,
                    tribes,
                    slot,
                }
            });
            let slots = arrange(self.cards, &self.meanings, units.collect());
            turn.places = slots.into_iter().zip(board).collect();
            turn.places.sort_unstable();
        }
        for &(slot, id) in &turn.places {
            if shop.item(id).slot != slot && !turn.arranged.contains(&(slot, id)) {
                turn.arranged.push((slot, id));
                let zone = Zone::Character;
                return Move {
                    act: Act::Reposition,
                    item: id,
                    zone,
                    slot,
                    target: NO_CARD,
                };
            }
        }
        Move {
            act: Act::EndTurn,
            item: NO_CARD,
            zone: Zone::None,
            slot: 0,
            target: NO_CARD,
        }
    }
}

/// What every option of a decision shares.
struct Facts {
    gold: i64,
    usual: f64,
    copies: Vec<(usize, i64)>,
    tribes: [i64; ALL_TRIBES],
}

fn each_bit(mut bits: u32, mut with: impl FnMut(usize)) {
    while bits != 0 {
        with(bits.trailing_zeros() as usize);
        bits &= bits - 1;
    }
}
