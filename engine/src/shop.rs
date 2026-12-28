//! The shop: a port of brawlin/shop.py, which explains the rules. What single cards do
//! is in shop_cards.rs.
//!
//! Cards on the table are known by a number that no other card of the shop ever has.
//! They stay in the order they came in, as in Python, where that decides some ties.

use crate::cards::{tribe, Card, Cards, Kind, Name};
use crate::chance::{Chance, Luck};
use crate::fight::{Fight, Fighter, InHand, Side, SLOTS};

pub const MAX_LEVEL: i64 = 6;
const XP_PER_LEVEL: i64 = 3;
const START_LEVEL: i64 = 2;
const MAX_GOLD: i64 = 12;
const TREASURE_SLOTS: usize = 3;
const MAX_TREASURE_LEVEL: i64 = 7;
const SKIP_GOLD: i64 = 2;
const TREASURE_CHOICES: usize = 3;
const HERO_CHOICES: usize = 4;
const HAND_SLOTS: usize = 4;
const ROLL_COST: i64 = 1;
/// How often a character turns up, and one of level 6.
const WEIGHT: usize = 10;
const TOP_LEVEL_WEIGHT: usize = 7;
/// The slot of a character that is not on the board.
const NOT_ON_BOARD: usize = 99;

/// In the order of the protocol, which also sorts our cards.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Zone {
    None = 0,
    Character = 1,
    Treasure = 3,
    Hand = 5,
    Shop = 6,
}

impl Zone {
    pub fn slots(self) -> usize {
        match self {
            Zone::None => 0,
            Zone::Character | Zone::Shop => SLOTS,
            Zone::Treasure => TREASURE_SLOTS,
            Zone::Hand => HAND_SLOTS,
        }
    }
}

pub type Spot = (Zone, usize);
/// A card on the table.
pub type Id = u32;
pub const NO_CARD: Id = 0;

/// A card on the table, with only what belongs to the card itself.
#[derive(Clone, Debug)]
pub struct Item {
    pub id: Id,
    pub card: usize,
    pub zone: Zone,
    pub slot: usize,
    pub attack: i64,
    pub health: i64,
    /// Until the end of the next fight.
    pub brawl: (i64, i64),
    /// What of that stays after a win.
    pub if_won: (i64, i64),
    /// If it is not the usual one.
    pub price: Option<i64>,
    pub counter: i64,
    /// If they changed.
    pub tribes: Option<u32>,
    /// Got this round.
    pub new: bool,
    /// What it is again after the next fight.
    pub before: Option<usize>,
}

/// A choice that waits for an answer.
#[derive(Clone, Debug)]
pub struct Pick {
    pub options: Vec<usize>,
    pub skip_gold: i64,
}

/// A card that comes with the next round; a random character if none is given.
#[derive(Clone, Copy, Default, Debug)]
pub struct Gift {
    pub card: Option<usize>,
    /// 0 for any up to ours.
    pub level: i64,
    pub stats: Option<(i64, i64)>,
}

/// What is remembered from round to round, besides the cards.
#[derive(Clone, Default, Debug)]
pub struct Run {
    pub next_gold: i64,
    pub next_xp: i64,
    pub gifts: Vec<Gift>,
    pub cheaper: i64,
    pub kills: i64,
    pub consoled: usize,
    pub offer_bonus: (i64, i64),
    pub monster_attack: i64,
    pub puffs: (i64, i64),
    pub spells_cast: i64,
    pub spell_discount: i64,
    pub royals_upgraded: i64,
    pub one_level: bool,
    /// Names, as `Card::same`.
    pub free_spells: Vec<usize>,
    pub finished_quests: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Act {
    EndTurn,
    Lock,
    Roll,
    Cast,
    Buy,
    Sell,
    Play,
    Reposition,
    Pick,
    Skip,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub act: Act,
    /// The card, or for a pick the number of the option.
    pub item: Id,
    pub zone: Zone,
    pub slot: usize,
    /// Whom a spell is cast on, or the treasure that is replaced.
    pub target: Id,
}

impl Move {
    fn plain(act: Act) -> Move {
        Move {
            act,
            item: NO_CARD,
            zone: Zone::None,
            slot: 0,
            target: NO_CARD,
        }
    }

    fn with(act: Act, item: Id, target: Id) -> Move {
        Move {
            item,
            target,
            ..Move::plain(act)
        }
    }

    fn to(act: Act, item: Id, zone: Zone, slot: usize) -> Move {
        Move {
            item,
            zone,
            slot,
            ..Move::plain(act)
        }
    }
}

/// What the player sees of a card besides its stats.
#[derive(Clone, Copy, Debug)]
pub struct Marks {
    pub cost: i64,
    pub movable: bool,
    pub pair: bool,
    pub triple: bool,
}

#[derive(Clone)]
pub struct Shop<'a> {
    pub cards: &'a Cards,
    pub luck: Luck<'a>,
    pub hero: Option<usize>,
    pub items: Vec<Item>,
    pub picks: Vec<Pick>,
    pub run: Run,
    pub round: i64,
    pub gold: i64,
    pub locked: bool,
    pub done: bool,
    pub level: i64,
    pub xp: i64,
    pub health: i64,
    pub income: i64,
    /// No more spells this round.
    pub spell_used: bool,
    /// Cast this round, for the fight.
    pub spells: Vec<usize>,
    /// Characters, this round.
    pub bought: i64,
    /// Whoever plays a game ends the turn when there are none.
    pub moves_left: i64,
    /// The card just bought shares its slot.
    crowded: bool,
    last_id: Id,
}

/// How many moves the time of a round is enough for: see moves.py.
pub fn moves_in(round: i64) -> i64 {
    (25 + 10 * round.max(1)).min(90)
}

impl<'a> Shop<'a> {
    pub fn new(cards: &'a Cards, hero: Option<usize>, luck: Luck<'a>, health: i64) -> Self {
        let mut shop = Shop {
            cards,
            luck,
            hero,
            items: Vec::with_capacity(32),
            picks: vec![],
            run: Run::default(),
            round: 0,
            gold: 0,
            locked: false,
            done: false,
            level: START_LEVEL,
            xp: 0,
            health,
            income: 0,
            spell_used: false,
            spells: vec![],
            bought: 0,
            moves_left: moves_in(1),
            crowded: false,
            last_id: NO_CARD,
        };
        shop.begin();
        shop
    }

    /// The turn, or the time for it.
    pub fn is_over(&self) -> bool {
        self.done || self.moves_left == 0
    }

    // Chance

    pub fn pick(&mut self, options: &[usize]) -> usize {
        options[self.luck.pick(options.len())]
    }

    pub fn pick_item(&mut self, options: &[Id]) -> Id {
        options[self.luck.pick(options.len())]
    }

    /// What turns up in a slot of the shop.
    pub fn offer(&mut self, kind: Kind, slot: usize) -> Option<usize> {
        let cards = self.cards;
        let character = kind == Kind::Character;
        let lowest = match (character, self.run.one_level) {
            (false, _) => 0,
            (true, true) => self.level,
            (true, false) => self.lowest_level(),
        };
        let mut out = self.run.finished_quests.clone();
        let ours = self.items.iter().filter(|item| self.is_ours(item));
        out.extend(
            ours.map(|item| self.known(item))
                .filter(|c| c.is_quest())
                .map(|c| c.same),
        );
        let animal = character && self.is_hero(Name::PiedPiper) && slot == self.first_slot();
        let possible = |card: &Card| {
            (lowest..=self.level).contains(&card.level)
                && match character {
                    true => {
                        !out.contains(&card.same) && (!animal || card.tribes & tribe::ANIMAL != 0)
                    }
                    false => self.level < MAX_LEVEL || !card.gives_xp(),
                }
        };
        let weight = |card: &Card| match character {
            true if card.level == MAX_LEVEL => TOP_LEVEL_WEIGHT,
            true => WEIGHT,
            false => 1,
        };
        let stock = &cards.stock[kind as usize];
        let options = stock.iter().filter(|&&card| possible(&cards.all[card]));
        let found: Vec<(usize, usize)> = options
            .map(|&card| (card, weight(&cards.all[card])))
            .collect();
        let total: usize = found.iter().map(|option| option.1).sum();
        if total == 0 {
            return None;
        }
        let mut left = self.luck.pick(total);
        for (card, own) in found {
            if left < own {
                return Some(card);
            }
            left -= own;
        }
        None
    }

    fn treasures_offered(&mut self, level: i64) -> Vec<usize> {
        let held: Vec<usize> = self
            .in_zone(Zone::Treasure)
            .iter()
            .map(|&id| self.known(self.item(id)).same)
            .collect();
        let mut options = self.of_level(Kind::Treasure, level);
        options.retain(|&card| !held.contains(&self.cards.all[card].same));
        self.luck.sample(options, TREASURE_CHOICES)
    }

    // Looking around

    pub fn known(&self, item: &Item) -> &'a Card {
        &self.cards.all[item.card]
    }

    pub fn find(&self, id: Id) -> Option<&Item> {
        self.items.iter().find(|item| item.id == id)
    }

    pub fn item(&self, id: Id) -> &Item {
        self.find(id).expect("the card is not on the table")
    }

    pub fn item_mut(&mut self, id: Id) -> &mut Item {
        self.items
            .iter_mut()
            .find(|item| item.id == id)
            .expect("the card is not on the table")
    }

    pub fn card(&self, id: Id) -> &'a Card {
        self.known(self.item(id))
    }

    pub fn remove(&mut self, id: Id) {
        self.items.retain(|item| item.id != id);
    }

    /// The cards in a zone, by slot. If two share one, the later one counts.
    pub fn in_zone(&self, zone: Zone) -> Vec<Id> {
        let mut found: Vec<(usize, Id)> = self
            .items
            .iter()
            .filter(|i| i.zone == zone)
            .map(|i| (i.slot, i.id))
            .collect();
        found.sort_by_key(|&(slot, _)| slot);
        let mut ids: Vec<(usize, Id)> = Vec::with_capacity(found.len());
        for (slot, id) in found {
            match ids.last_mut() {
                Some(last) if last.0 == slot => last.1 = id,
                _ => ids.push((slot, id)),
            }
        }
        ids.into_iter().map(|(_, id)| id).collect()
    }

    fn at(&self, zone: Zone, slot: usize) -> Option<Id> {
        let there = |item: &&Item| item.zone == zone && item.slot == slot;
        self.items.iter().rev().find(there).map(|item| item.id)
    }

    pub fn taken(&self, zone: Zone, slot: usize) -> bool {
        self.at(zone, slot).is_some()
    }

    pub fn is_ours(&self, item: &Item) -> bool {
        matches!(item.zone, Zone::Character | Zone::Hand)
            && self.known(item).kind == Kind::Character
    }

    /// Characters on the board, then those in the hand.
    pub fn ours(&self) -> Vec<Id> {
        let mut found: Vec<(Spot, Id)> = self
            .items
            .iter()
            .filter(|item| self.is_ours(item))
            .map(|item| ((item.zone, item.slot), item.id))
            .collect();
        found.sort_by_key(|&(spot, _)| spot);
        found.into_iter().map(|(_, id)| id).collect()
    }

    /// Characters that the shop offers.
    pub fn offers(&self) -> Vec<Id> {
        let mut found = self.in_zone(Zone::Shop);
        found.retain(|&id| self.card(id).kind == Kind::Character);
        found
    }

    pub fn is_hero(&self, name: Name) -> bool {
        self.hero
            .is_some_and(|hero| self.cards.all[hero].name == name)
    }

    pub fn treasures(&self) -> Vec<usize> {
        self.in_zone(Zone::Treasure)
            .iter()
            .map(|&id| self.item(id).card)
            .collect()
    }

    /// How often a treasure works: twice with Mimic, for example.
    pub fn times(&self, treasure: Name) -> i64 {
        let held = self.items.iter().filter(|item| item.zone == Zone::Treasure);
        if !held.clone().any(|item| self.known(item).name == treasure) {
            return 0; // nearly always
        }
        self.bare_side().count(treasure)
    }

    /// Tribes that all our characters belong to.
    pub fn everyone(&self) -> u32 {
        let mut everyone = 0;
        if self.is_hero(Name::Beauty) {
            everyone |= tribe::GOOD | tribe::EVIL;
        }
        if self.times(Name::WorldTree) > 0 {
            everyone |= tribe::ALL;
        }
        everyone
    }

    pub fn tribes(&self, item: &Item) -> u32 {
        item.tribes.unwrap_or(self.known(item).tribes)
    }

    pub fn is_a(&self, id: Id, tribe: u32) -> bool {
        (self.tribes(self.item(id)) | self.everyone()) & tribe != 0
    }

    pub fn up_to(&self, kind: Kind, level: i64) -> Vec<usize> {
        let stock = self.cards.stock[kind as usize].iter().copied();
        stock
            .filter(|&card| self.cards.all[card].level <= level)
            .collect()
    }

    pub fn of_level(&self, kind: Kind, level: i64) -> Vec<usize> {
        let stock = self.cards.stock[kind as usize].iter().copied();
        stock
            .filter(|&card| self.cards.all[card].level == level)
            .collect()
    }

    // The round

    /// What happens from the end of one fight to the player's first move.
    pub fn next_round(&mut self) {
        self.round += 1;
        for at in 0..self.items.len() {
            let item = &mut self.items[at];
            (item.brawl, item.if_won, item.new) = ((0, 0), (0, 0), false);
            if let Some(before) = item.before {
                let id = item.id;
                self.transform(id, before);
                self.items[at].before = None;
                self.items[at].new = false;
            }
        }
        (self.done, self.spell_used, self.bought) = (false, false, 0);
        self.moves_left = moves_in(self.round);
        self.spells.clear();
        self.income = (self.round + 1).min(MAX_GOLD);
        self.gold = self.income + self.run.next_gold + self.extra_income();
        if self.round > 1 {
            self.gain_xp(1 + self.run.next_xp);
        }
        (self.run.next_gold, self.run.next_xp) = (0, 0);
        let kept = self.locked;
        self.locked = false;
        self.stock_shop(kept, true);
        self.round_started();
        self.merge(NO_CARD);
    }

    pub fn gain_xp(&mut self, amount: i64) {
        for _ in 0..amount {
            if self.level == MAX_LEVEL {
                self.xp = 0;
                return;
            }
            self.xp += 1;
            if self.xp == XP_PER_LEVEL {
                self.xp = 0;
                self.level_up();
            }
        }
    }

    /// Fill the shop. A locked one keeps its cards and fills the gaps. As a round starts,
    /// the last of its new characters can be one that was destined to come.
    fn stock_shop(&mut self, keep: bool, starts: bool) {
        if !keep {
            for id in self.in_zone(Zone::Shop) {
                self.remove(id);
            }
        }
        let mut taken = [false; SLOTS];
        for item in self.items.iter().filter(|item| item.zone == Zone::Shop) {
            taken[item.slot] = true;
        }
        let mut empty = self.slots();
        empty.retain(|&(slot, _)| !taken[slot]);
        let characters = empty.iter().filter(|spot| spot.1 == Kind::Character);
        let last = characters.map(|spot| spot.0).max();
        let fate = self.destined().filter(|_| starts);
        for (slot, kind) in empty {
            let card = match fate {
                Some(card) if last == Some(slot) => Some(card),
                _ => self.offer(kind, slot),
            };
            if let Some(card) = card {
                let id = self.add(card, Zone::Shop, slot);
                let (attack, health) = self.fresh(card, slot);
                self.give(id, attack, health, true);
            }
        }
        self.run.one_level = false;
    }

    // Moves

    /// Every legal move, in the order of moves.py.
    pub fn moves(&self) -> Vec<Move> {
        if let Some(pick) = self.picks.first() {
            let held = self.in_zone(Zone::Treasure);
            let treasure = self.cards.all[pick.options[0]].kind == Kind::Treasure;
            let full = treasure && held.len() == TREASURE_SLOTS;
            let replaced = if full { held } else { vec![NO_CARD] };
            let mut moves = vec![];
            for option in 0..pick.options.len() as Id {
                moves.extend(
                    replaced
                        .iter()
                        .map(|&old| Move::with(Act::Pick, option, old)),
                );
            }
            moves.push(Move::plain(Act::Skip));
            return moves;
        }
        if self.done {
            return vec![];
        }
        let mut moves = Vec::with_capacity(128);
        moves.extend([Move::plain(Act::EndTurn), Move::plain(Act::Lock)]);
        if self.gold >= ROLL_COST {
            moves.push(Move::plain(Act::Roll));
        }
        let mut taken = [[false; SLOTS]; 2];
        for item in &self.items {
            match item.zone {
                Zone::Character => taken[0][item.slot] = true,
                Zone::Hand => taken[1][item.slot] = true,
                _ => {}
            }
        }
        let count = |row: [bool; SLOTS]| row.iter().filter(|&&taken| taken).count();
        let room = count(taken[0]) < SLOTS || count(taken[1]) < HAND_SLOTS;
        let everywhere = || {
            let board = (0..SLOTS).map(|slot| (Zone::Character, slot));
            board.chain((0..HAND_SLOTS).map(|slot| (Zone::Hand, slot)))
        };
        for item in &self.items {
            let marks = self.marks(item);
            if !marks.movable {
                continue;
            }
            let spell = self.known(item).kind == Kind::Spell;
            match item.zone {
                _ if spell => match self.targets(item.card) {
                    None => moves.push(Move::with(Act::Cast, item.id, NO_CARD)),
                    Some(targets) => moves.extend(
                        targets
                            .into_iter()
                            .map(|t| Move::with(Act::Cast, item.id, t)),
                    ),
                },
                Zone::Shop if room || marks.triple => {
                    moves.extend(everywhere().map(|(z, slot)| Move::to(Act::Buy, item.id, z, slot)))
                }
                Zone::Character | Zone::Hand => {
                    moves.push(Move::with(Act::Sell, item.id, NO_CARD));
                    for (zone, slot) in everywhere() {
                        let leaves = item.zone != zone;
                        if (zone, slot) == (item.zone, item.slot)
                            || (leaves && zone == Zone::Hand && taken[1][slot])
                        {
                            continue;
                        }
                        let plays = leaves && zone == Zone::Character;
                        let act = if plays { Act::Play } else { Act::Reposition };
                        moves.push(Move::to(act, item.id, zone, slot));
                    }
                }
                _ => {}
            }
        }
        moves
    }

    /// Do one of the legal moves.
    pub fn apply(&mut self, choice: Move) {
        let Move {
            item,
            zone,
            slot,
            target,
            ..
        } = choice;
        match choice.act {
            Act::Buy => self.buy(item, zone, slot),
            Act::Sell => self.sell(item),
            Act::Play | Act::Reposition => self.put(item, zone, slot),
            Act::Roll => {
                self.gold -= ROLL_COST;
                self.roll();
            }
            Act::Lock => self.locked = !self.locked,
            Act::Cast => self.cast(item, target),
            Act::Pick => self.answer(Some(item as usize), target),
            Act::Skip => self.answer(None, NO_CARD),
            Act::EndTurn => self.done = true,
        }
        self.moves_left = (self.moves_left - 1).max(0);
        self.hurt();
        self.merge(NO_CARD);
    }

    pub fn roll(&mut self) {
        self.locked = false;
        self.stock_shop(false, false);
        self.rolled();
    }

    fn buy(&mut self, id: Id, zone: Zone, slot: usize) {
        self.gold -= self.cost(self.item(id));
        self.place(id, zone, slot);
        let item = self.item_mut(id);
        (item.price, item.new) = (None, true);
        self.bought += 1;
        self.after_buying(id);
        self.merge(id);
        self.crowded = false;
    }

    /// Put a card in from outside; whatever is there goes to a free slot. A spell cannot go
    /// to the board, so then the new card does.
    fn place(&mut self, id: Id, zone: Zone, slot: usize) {
        let there = self.at(zone, slot);
        let item = self.item_mut(id);
        (item.zone, item.slot) = (zone, slot);
        if let Some(there) = there {
            let free = self.free_spot();
            if let Some((Zone::Character, slot)) = free {
                if self.card(there).kind != Kind::Character {
                    let item = self.item_mut(id);
                    (item.zone, item.slot) = (Zone::Character, slot);
                    return;
                }
            }
            match free.filter(|free| free.0 == Zone::Hand || self.mergeable(id).is_none()) {
                Some(free) => {
                    let there = self.item_mut(there);
                    (there.zone, there.slot) = free;
                }
                // Both share the slot, until a triple makes room.
                None => self.crowded = true,
            }
        }
    }

    /// The hand comes first.
    pub fn free_spot(&self) -> Option<Spot> {
        let mut taken = [[false; SLOTS]; 2];
        for item in &self.items {
            match item.zone {
                Zone::Character => taken[1][item.slot] = true,
                Zone::Hand => taken[0][item.slot] = true,
                _ => {}
            }
        }
        let free = |row: [bool; SLOTS], slots: usize| (0..slots).find(|&slot| !row[slot]);
        free(taken[0], HAND_SLOTS)
            .map(|slot| (Zone::Hand, slot))
            .or(free(taken[1], SLOTS).map(|slot| (Zone::Character, slot)))
    }

    /// Whoever is there changes places with it.
    fn put(&mut self, id: Id, zone: Zone, slot: usize) {
        let (old, there) = (self.item(id), self.at(zone, slot));
        let spot = (old.zone, old.slot);
        if let Some(there) = there {
            let there = self.item_mut(there);
            (there.zone, there.slot) = spot;
        }
        let item = self.item_mut(id);
        (item.zone, item.slot) = (zone, slot);
    }

    fn sell(&mut self, id: Id) {
        let card = self.card(id);
        self.gold += match card.name {
            Name::GoldenChicken => 2 * card.copies(),
            _ => 1,
        };
        self.remove(id);
    }

    // Upgrades and treasures

    /// Upgrade characters that are there often enough.
    pub fn merge(&mut self, last: Id) {
        while let Some(mut copies) = self.mergeable(last) {
            if self.crowded {
                let others: Vec<Id> = copies.all.iter().copied().filter(|&c| c != last).collect();
                copies.place = self.pick_item(&others);
            }
            let place = self.item(copies.place).clone();
            let rest = copies.all.iter().filter(|&&copy| copy != copies.place);
            let mut found = vec![copies.place];
            found.extend(rest.take(copies.needed - 1));
            // A Lonely Prince and a Frog Prince make an upgraded Frog Prince.
            let own = found.iter().map(|&id| self.item(id).card);
            let own = own
                .clone()
                .find(|&card| self.cards.all[card].guest)
                .unwrap_or(place.card);
            let golden = self.cards.all[own].upgrade.expect("nothing to upgrade to");
            let known = &self.cards.all[golden];
            let (mut gained, mut brawl, mut if_won) = ((0, 0), (0, 0), (0, 0));
            for &id in &found {
                let item = self.item(id);
                gained = sum(gained, self.gained(item));
                brawl = sum(brawl, item.brawl);
                if_won = sum(if_won, item.if_won);
            }
            if known.name == Name::Triply {
                // What counted twice now counts three times.
                gained = ((gained.0 * 3).div_euclid(2), (gained.1 * 3).div_euclid(2));
            }
            for id in found {
                self.remove(id);
            }
            let id = self.add(golden, place.zone, place.slot);
            let new = self.item_mut(id);
            (new.attack, new.health) = sum((known.attack, known.health), gained);
            (new.brawl, new.if_won) = (brawl, if_won);
            (new.new, new.tribes) = (true, place.tribes);
            let level = self.triple_reward(golden);
            if level != 0 {
                self.find_treasure(level);
            }
            self.fulfilled(golden);
            if self.is_a(id, tribe::ROYAL) {
                self.run.royals_upgraded += 1;
            }
        }
    }

    fn mergeable(&self, last: Id) -> Option<Copies> {
        let mut ours = self.ours();
        ours.retain(|&id| !self.card(id).golden);
        for (at, &first) in ours.iter().enumerate() {
            let family = self.card(first).family;
            let same = |id: &Id| self.card(*id).family == family;
            if ours[..at].iter().any(same) {
                continue;
            }
            let needed = self.copies_needed(self.card(first));
            if needed == 0 || self.card(first).upgrade.is_none() {
                continue;
            }
            let all: Vec<Id> = ours[at..].iter().copied().filter(same).collect();
            if all.len() >= needed {
                let place = if all.contains(&last) { last } else { first };
                return Some(Copies { all, needed, place });
            }
        }
        None
    }

    pub fn gained(&self, item: &Item) -> (i64, i64) {
        let card = self.known(item);
        (item.attack - card.attack, item.health - card.health)
    }

    /// Upgrade a character without needing copies.
    pub fn upgrade(&mut self, id: Id) {
        let golden = self.card(id).upgrade.expect("nothing to upgrade to");
        let gained = self.gained(self.item(id));
        let known = &self.cards.all[golden];
        let item = self.item_mut(id);
        (item.card, item.before) = (golden, None);
        (item.attack, item.health) = sum((known.attack, known.health), gained);
        self.fulfilled(golden);
    }

    pub fn find_treasure(&mut self, level: i64) {
        let level = self.treasure_level(level);
        for id in self.in_zone(Zone::Treasure) {
            if matches!(self.card(id).name, Name::MagicRunes | Name::TreasureMap) {
                self.remove(id);
            }
        }
        let options = self.treasures_offered(level.min(MAX_TREASURE_LEVEL));
        self.choose_treasure(options);
    }

    pub fn choose_treasure(&mut self, options: Vec<usize>) {
        if !options.is_empty() {
            self.picks.push(Pick {
                options,
                skip_gold: SKIP_GOLD,
            });
        }
    }

    pub fn find_hero(&mut self) {
        let mut others = self.cards.stock[Kind::Hero as usize].clone();
        others.retain(|&hero| Some(hero) != self.hero);
        let options = self.luck.sample(others, HERO_CHOICES);
        self.picks.push(Pick {
            options,
            skip_gold: 0,
        });
    }

    fn answer(&mut self, chosen: Option<usize>, replaced: Id) {
        let pick = self.picks.remove(0);
        let Some(chosen) = chosen else {
            self.gold += pick.skip_gold;
            return;
        };
        let card = pick.options[chosen];
        if self.cards.all[card].kind == Kind::Hero {
            self.hero = Some(card);
            if !self.is_hero(Name::Sphinx) {
                self.run.free_spells.clear();
            }
            self.became();
            return;
        }
        if replaced != NO_CARD {
            let old = self.card(replaced).name;
            self.remove(replaced);
            self.lost_treasure(old);
        }
        let free = (0..TREASURE_SLOTS).find(|&slot| !self.taken(Zone::Treasure, slot));
        let id = self.add(card, Zone::Treasure, free.expect("no room for a treasure"));
        self.got_treasure(id);
    }

    pub fn add(&mut self, card: usize, zone: Zone, slot: usize) -> Id {
        let known = &self.cards.all[card];
        self.last_id += 1;
        self.items.push(Item {
            id: self.last_id,
            card,
            zone,
            slot,
            attack: known.attack,
            health: known.health,
            brawl: (0, 0),
            if_won: (0, 0),
            price: None,
            counter: known.quest(),
            tribes: None,
            new: false,
            before: None,
        });
        self.last_id
    }

    /// Get a card in the first free slot, if there is one. Spells only go to the hand.
    pub fn receive(&mut self, card: usize) -> Option<Id> {
        let spell = self.cards.all[card].kind == Kind::Spell;
        let (zone, slot) = self.free_spot()?;
        if spell && zone != Zone::Hand {
            return None;
        }
        let id = self.add(card, zone, slot);
        let item = self.item_mut(id);
        item.new = true;
        item.price = spell.then_some(0);
        Some(id)
    }

    // What the player and the fight see

    pub fn cost(&self, item: &Item) -> i64 {
        (item.price.unwrap_or(self.known(item).cost) - self.discount(item)).max(0)
    }

    pub fn marks(&self, item: &Item) -> Marks {
        let (card, cost) = (self.known(item), self.cost(item));
        let offered = item.zone == Zone::Shop;
        let mut marks = Marks {
            cost,
            movable: !offered || cost <= self.gold,
            pair: false,
            triple: false,
        };
        if card.kind == Kind::Spell {
            marks.movable &= !self.spell_used;
        } else if offered && !card.golden {
            let needed = self.copies_needed(card);
            if needed > 0 && card.upgrade.is_some() {
                let (mut have, mut offers) = (0, 0);
                for other in &self.items {
                    let known = self.known(other);
                    let same = known.kind == Kind::Character && !known.golden;
                    if same && known.family == card.family {
                        match other.zone {
                            Zone::Shop => offers += 1,
                            _ => have += 1,
                        }
                    }
                }
                marks.triple = have + 1 >= needed;
                marks.pair = !marks.triple && (have > 0 || offers >= needed);
            }
        }
        if offered && card.kind == Kind::Character {
            marks.movable &= marks.triple || self.free_spot().is_some();
        }
        marks
    }

    fn bare_side(&self) -> Side {
        let held = &self.treasures();
        let mut side = Side::new(self.cards, self.level, self.hero, held, vec![], vec![]);
        side.royals = self.run.royals_upgraded;
        side
    }

    fn fighter(&self, item: &Item, side: usize) -> Fighter {
        let (attack, health) = sum((item.attack, item.health), item.brawl);
        let mut fighter = Fighter::new(
            item.card,
            (attack, health),
            item.slot,
            self.tribes(item),
            side,
        );
        fighter.quest = item.counter;
        fighter
    }

    /// Our side for a fight, with the bonuses the characters have now.
    pub fn side(&self, side: usize) -> (Side, Vec<Fighter>) {
        let ids = self.in_zone(Zone::Character);
        let fighters = |side| {
            ids.iter()
                .map(|&id| self.fighter(self.item(id), side))
                .collect()
        };
        let still = Fight::still(self.cards, self.bare_side(), fighters(0));
        let mut found: Vec<Fighter> = fighters(side);
        for (who, fighter) in found.iter_mut().enumerate() {
            let extra = self.bonus(&still, who);
            fighter.attack += extra.0;
            fighter.health += extra.1;
            fighter.full = fighter.health;
        }
        let copies = |fighter: &Fighter| self.cards.all[fighter.card].name == Name::ShoulderFaeries;
        if found.iter().any(copies) {
            // What they copy counts for the whole fight.
            let shown = self.stats();
            for (id, fighter) in ids.iter().zip(&mut found).filter(|(_, f)| copies(f)) {
                let at = self.items.iter().position(|item| item.id == *id);
                (fighter.attack, fighter.health) = shown[at.expect("a card")];
                fighter.full = fighter.health;
            }
        }
        let hand = self.ours().into_iter().map(|id| self.item(id));
        let hand = hand
            .filter(|item| item.zone == Zone::Hand)
            .map(|item| InHand {
                card: item.card,
                attack: item.attack + item.brawl.0,
                health: item.health + item.brawl.1,
            });
        let (spells, hand) = (self.spells.clone(), hand.collect());
        let mut ours = Side::new(
            self.cards,
            self.level,
            self.hero,
            &self.treasures(),
            spells,
            hand,
        );
        ours.monsters = self.run.monster_attack;
        ours.royals = self.run.royals_upgraded;
        (ours, found)
    }

    /// Attack and health of every card as shown, bonuses included; 0 for other cards.
    pub fn stats(&self) -> Vec<(i64, i64)> {
        let board = self.in_zone(Zone::Character);
        let mut fighters: Vec<Fighter> = board
            .iter()
            .map(|&id| self.fighter(self.item(id), 0))
            .collect();
        let mut who = Vec::with_capacity(self.items.len());
        for item in &self.items {
            who.push(
                board
                    .iter()
                    .position(|&id| id == item.id)
                    .unwrap_or_else(|| {
                        let mut fighter = self.fighter(item, 0);
                        fighter.slot = NOT_ON_BOARD;
                        fighters.push(fighter);
                        fighters.len() - 1
                    }),
            );
        }
        let still = Fight::still(self.cards, self.bare_side(), fighters);
        let shown = who.iter().zip(&self.items).map(|(&who, item)| {
            if self.known(item).kind != Kind::Character {
                return (0, 0);
            }
            sum(
                (still.all[who].attack, still.all[who].health),
                self.bonus(&still, who),
            )
        });
        let mut shown = shown.collect();
        self.copy_best(&mut shown);
        shown
    }
}

struct Copies {
    all: Vec<Id>,
    needed: usize,
    place: Id,
}

pub fn sum(a: (i64, i64), b: (i64, i64)) -> (i64, i64) {
    (a.0 + b.0, a.1 + b.1)
}

/// Both sides fight, and both shops take over what that changed. A ghost is the board of
/// someone who is out, and does not change.
pub fn brawl<'a>(
    one: &mut Shop<'a>,
    other: &mut Shop<'a>,
    seed: u64,
    ghost: bool,
) -> crate::fight::Outcome {
    let (ours, mut fighters) = one.side(0);
    let (theirs, more) = other.side(1);
    fighters.extend(more);
    let cards = one.cards;
    let mut fight = Fight::new(
        cards,
        [ours, theirs],
        fighters,
        Luck::new(Chance::Seed(seed)),
    );
    let outcome = fight.run();
    for (side, shop) in [one, other].into_iter().enumerate() {
        if side == 0 || !ghost {
            shop.fought(&fight, side, outcome);
        }
    }
    outcome
}
