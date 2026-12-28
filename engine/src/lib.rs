//! The game engine of brawlin, compiled. brawlin/fast.py talks to it; the Python engine
//! has the same rules and stays the one to compare with. See docs/fast-engine.md.

pub mod abilities;
pub mod cards;
pub mod chance;
pub mod fight;
pub mod game;
mod places;
pub mod placing;
pub mod player;
pub mod rate;
pub mod search;
pub mod shop;
mod shop_cards;
mod state;

use cards::Cards;
use chance::{Chance, Luck};
use fight::{Fight, Fighter, InHand, Outcome, Side, SLOTS};
use game::Game;
use player::{Mind, Sizes, Thought, Turn, Way};
use search::{End, Judge, Line, Rival, Rivals, Search};
use shop::{brawl, Act, Move, Shop};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const FAILED: i64 = -1;
const NO_ROOM: i64 = -2;
const LOST: i64 = -3; // the script did not fit

/// Reads the numbers that fast.py wrote.
struct Reader<'a>(slice::Iter<'a, i64>);

impl Reader<'_> {
    fn next(&mut self) -> i64 {
        *self.0.next().expect("the board ends too early")
    }

    fn card(&mut self, cards: &Cards) -> usize {
        let card = self.next() as usize;
        assert!(card < cards.all.len(), "no such card");
        card
    }

    fn list(&mut self, cards: &Cards) -> Vec<usize> {
        (0..self.next()).map(|_| self.card(cards)).collect()
    }

    /// One side of a fight. Its fighters join the others.
    fn side(&mut self, cards: &Cards, side: usize, fighters: &mut Vec<Fighter>) -> Side {
        let level = self.next();
        let hero = Some(self.next())
            .filter(|&hero| hero >= 0)
            .map(|hero| hero as usize);
        let (monsters, royals) = (self.next(), self.next());
        let (treasures, spells) = (self.list(cards), self.list(cards));
        let hand = (0..self.next())
            .map(|_| InHand {
                card: self.card(cards),
                attack: self.next(),
                health: self.next(),
            })
            .collect();
        for _ in 0..self.next() {
            let (card, attack) = (self.card(cards), self.next());
            let (health, slot) = (self.next(), self.next() as usize);
            let tribes = self.next() as u32;
            let mut fighter = Fighter::new(card, (attack, health), slot, tribes, side);
            fighter.full = self.next();
            fighter.quest = self.next();
            assert!(fighter.slot < SLOTS, "no such slot");
            fighters.push(fighter);
        }
        let mut side = Side::new(cards, level, hero, &treasures, spells, hand);
        (side.monsters, side.royals) = (monsters, royals);
        side
    }
}

/// Both sides as a fight starts.
struct Boards {
    sides: [Side; 2],
    fighters: Vec<Fighter>,
}

impl Boards {
    fn read(cards: &Cards, numbers: &[i64]) -> Boards {
        let mut from = Reader(numbers.iter());
        let mut fighters = vec![];
        let sides = [0, 1].map(|side| from.side(cards, side, &mut fighters));
        Boards { sides, fighters }
    }

    fn fight<'a>(&self, cards: &'a Cards, luck: Luck<'a>) -> Fight<'a> {
        Fight::new(cards, self.sides.clone(), self.fighters.clone(), luck)
    }
}

/// Everything a fight leaves behind, in the order that fast.py reads it.
fn write(fight: &Fight, outcome: Outcome) -> Vec<i64> {
    let winner = outcome.winner.map_or(-1, |winner| winner as i64);
    let mut out = vec![
        winner,
        outcome.damage,
        outcome.attacks,
        fight.luck.count as i64,
    ];
    for side in &fight.sides {
        let spoils = &side.spoils;
        out.extend([spoils.gold, spoils.offers, spoils.monsters, spoils.puffs]);
        out.extend([spoils.discount, spoils.lucky, side.fallen, side.summoned]);
        let place = |who: usize| side.fighters.iter().position(|&f| f == who);
        out.push(
            spoils
                .first_dead
                .map_or(-1, |who| place(who).map_or(-2, |at| at as i64)),
        );
        out.push(spoils.recruits.len() as i64);
        out.extend(spoils.recruits.iter().map(|&golden| golden as i64));
        out.push(side.fighters.len() as i64);
        for &f in &side.fighters {
            let f = &fight.all[f];
            out.extend([f.attack, f.health, f.full, f.quest]);
            out.push(f.became.map_or(-1, |card| card as i64));
            out.extend([f.reborn as i64, f.broken as i64, f.dead as i64]);
            out.extend([f.gained.0, f.gained.1, f.bonus.0, f.bonus.1]);
        }
        let board = side.alive(fight::EVERYWHERE);
        out.push(board.len() as i64);
        for f in board {
            let f = &fight.all[f];
            out.extend([f.slot as i64, f.card as i64, f.attack, f.health, f.full]);
            out.extend([f.tribes as i64, f.bonus.0, f.bonus.1]);
        }
    }
    out
}

/// A panic must not leave the library, so it becomes a number.
fn guarded(work: impl FnOnce() -> i64) -> i64 {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or(FAILED)
}

/// # Safety
/// `text` must be `length` bytes long. Free the result with `cards_free`.
#[no_mangle]
pub unsafe extern "C" fn cards_new(text: *const u8, length: usize) -> *mut Cards {
    let text = slice::from_raw_parts(text, length);
    let parsed = catch_unwind(|| {
        let text = std::str::from_utf8(text).map_err(|error| error.to_string())?;
        Cards::parse(text)
    });
    match parsed {
        Ok(Ok(cards)) => Box::into_raw(Box::new(cards)),
        Ok(Err(problem)) => {
            eprintln!("card table: {problem}");
            std::ptr::null_mut()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `cards` must come from `cards_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn cards_free(cards: *mut Cards) {
    if !cards.is_null() {
        drop(Box::from_raw(cards));
    }
}

/// One fight. Without a script the seed decides. Returns how many numbers it wrote.
///
/// # Safety
/// The pointers must be valid for the lengths given with them.
#[no_mangle]
pub unsafe extern "C" fn fight_run(
    cards: *const Cards,
    boards: *const i64,
    boards_length: usize,
    seed: u64,
    script: *const i64,
    script_length: usize,
    out: *mut i64,
    room: usize,
) -> i64 {
    let (cards, boards) = (&*cards, slice::from_raw_parts(boards, boards_length));
    let chance = match script.is_null() {
        true => Chance::Seed(seed),
        false => Chance::Script(slice::from_raw_parts(script, script_length)),
    };
    guarded(|| {
        let mut fight = Boards::read(cards, boards).fight(cards, Luck::new(chance));
        let outcome = fight.run();
        if fight.luck.lost {
            return LOST;
        }
        hand_over(&write(&fight, outcome), out, room)
    })
}

/// The same fight many times. Writes the wins of both sides, the draws, and the damage
/// that each side took in all.
///
/// # Safety
/// The pointers must be valid for the lengths given with them, and `out` for 5 numbers.
#[no_mangle]
pub unsafe extern "C" fn fight_odds(
    cards: *const Cards,
    boards: *const i64,
    boards_length: usize,
    seed: u64,
    times: u64,
    out: *mut i64,
) -> i64 {
    let (cards, boards) = (&*cards, slice::from_raw_parts(boards, boards_length));
    guarded(|| {
        let boards = Boards::read(cards, boards);
        let mut found = [0i64; 5];
        for time in 0..times {
            // Far apart, so that no two fights share their luck.
            let own = seed ^ time.wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let outcome = boards.fight(cards, Luck::new(Chance::Seed(own))).run();
            match outcome.winner {
                Some(winner) => {
                    found[winner] += 1;
                    found[4 - winner] += outcome.damage;
                }
                None => found[2] += 1,
            }
        }
        slice::from_raw_parts_mut(out, 5).copy_from_slice(&found);
        5
    })
}

/// # Safety
/// `out` must have room for `room` numbers.
unsafe fn hand_over(found: &[i64], out: *mut i64, room: usize) -> i64 {
    if found.len() > room {
        return NO_ROOM;
    }
    slice::from_raw_parts_mut(out, found.len()).copy_from_slice(found);
    found.len() as i64
}

/// A new shop, before its first round. A hero of -1 is none.
///
/// # Safety
/// `cards` must stay for as long as the shop. Free it with `shop_free`.
#[no_mangle]
pub unsafe extern "C" fn shop_new(
    cards: *const Cards,
    hero: i64,
    health: i64,
    seed: u64,
) -> *mut Shop<'static> {
    let cards: &'static Cards = &*cards;
    let hero = usize::try_from(hero).ok();
    let made = catch_unwind(|| Shop::new(cards, hero, Luck::new(Chance::Seed(seed)), health));
    made.map_or(std::ptr::null_mut(), |shop| Box::into_raw(Box::new(shop)))
}

/// A shop as `shop_state` wrote it, or as fast_shop.py wrote one in Python.
///
/// # Safety
/// `numbers` must be `length` long, and `cards` must stay for as long as the shop.
#[no_mangle]
pub unsafe extern "C" fn shop_load(
    cards: *const Cards,
    numbers: *const i64,
    length: usize,
    seed: u64,
) -> *mut Shop<'static> {
    let cards: &'static Cards = &*cards;
    let numbers = slice::from_raw_parts(numbers, length);
    let made = catch_unwind(|| state::read(cards, numbers, Luck::new(Chance::Seed(seed))));
    made.map_or(std::ptr::null_mut(), |shop| Box::into_raw(Box::new(shop)))
}

/// What the player sees of each card: attack, health, cost, and whether it can be moved,
/// makes a pair and makes a triple.
///
/// # Safety
/// `shop` must come from `shop_new` or `shop_load`, and `out` must have room for `room` numbers.
#[no_mangle]
pub unsafe extern "C" fn shop_shown(shop: *const Shop<'static>, out: *mut i64, room: usize) -> i64 {
    let shop = &*shop;
    guarded(|| hand_over(&state::shown(shop), out, room))
}

/// How many choices chance has made.
///
/// # Safety
/// `shop` must come from `shop_new` or `shop_load`.
#[no_mangle]
pub unsafe extern "C" fn shop_choices(shop: *const Shop<'static>) -> i64 {
    (*shop).luck.count as i64
}

/// # Safety
/// `shop` must come from `shop_new` or `shop_load` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn shop_free(shop: *mut Shop<'static>) {
    if !shop.is_null() {
        drop(Box::from_raw(shop));
    }
}

/// # Safety
/// `shop` must come from `shop_new` or `shop_load`.
#[no_mangle]
pub unsafe extern "C" fn shop_next_round(shop: *mut Shop<'static>) -> i64 {
    let shop = &mut *shop;
    guarded(|| {
        shop.next_round();
        0
    })
}

/// Do a legal move, by its number in the list of `shop_moves`.
///
/// # Safety
/// `shop` must come from `shop_new` or `shop_load`.
#[no_mangle]
pub unsafe extern "C" fn shop_apply(shop: *mut Shop<'static>, chosen: usize) -> i64 {
    let shop = &mut *shop;
    guarded(|| {
        shop.apply(shop.moves()[chosen]);
        0
    })
}

/// Writes every legal move as five numbers: what, which card, zone, slot, target. Cards
/// are given by their place on the table, or -1; a pick by the number of the option.
///
/// # Safety
/// `shop` must come from `shop_new` or `shop_load`, and `out` must have room for `room` numbers.
#[no_mangle]
pub unsafe extern "C" fn shop_moves(shop: *const Shop<'static>, out: *mut i64, room: usize) -> i64 {
    let shop = &*shop;
    guarded(|| {
        let place = |id| {
            shop.items
                .iter()
                .position(|i| i.id == id)
                .map_or(-1, |at| at as i64)
        };
        let mut found = vec![];
        for choice in shop.moves() {
            let item = match choice.act {
                Act::Pick => choice.item as i64,
                _ => place(choice.item),
            };
            let (zone, slot) = (choice.zone as i64, choice.slot as i64);
            found.extend([choice.act as i64, item, zone, slot, place(choice.target)]);
        }
        hand_over(&found, out, room)
    })
}

/// # Safety
/// `shop` must come from `shop_new` or `shop_load`, and `out` must have room for `room` numbers.
#[no_mangle]
pub unsafe extern "C" fn shop_state(shop: *const Shop<'static>, out: *mut i64, room: usize) -> i64 {
    let shop = &*shop;
    guarded(|| hand_over(&state::write(shop), out, room))
}

/// Two shops fight, and both take over what that changed. Writes the winner, the damage
/// and the number of attacks.
///
/// # Safety
/// Both must come from `shop_new` or `shop_load`, and not be the same; `out` must hold 3 numbers.
#[no_mangle]
pub unsafe extern "C" fn shop_brawl(
    one: *mut Shop<'static>,
    other: *mut Shop<'static>,
    seed: u64,
    out: *mut i64,
) -> i64 {
    if one == other {
        return FAILED;
    }
    let (one, other) = (&mut *one, &mut *other);
    guarded(|| {
        let end = brawl(one, other, seed, false);
        let winner = end.winner.map_or(-1, |winner| winner as i64);
        hand_over(&[winner, end.damage, end.attacks], out, 3)
    })
}

/// Writes for each arrangement of `ours` the fights won minus those lost, on average, of
/// `times` against each rival. An arrangement is as in placing.rs.
///
/// # Safety
/// All shops must come from `shop_new`, `shop_load` or `game_shop`; there must be `count`
/// rivals and `many` arrangements of 7 numbers, and `out` must hold `many` numbers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn shop_places(
    ours: *const Shop<'static>,
    rivals: *const *const Shop<'static>,
    count: usize,
    layouts: *const [i64; SLOTS],
    many: usize,
    seed: u64,
    times: u64,
    out: *mut f64,
) -> i64 {
    let ours = &*ours;
    let rivals: Vec<&Shop> = slice::from_raw_parts(rivals, count)
        .iter()
        .map(|&rival| &*rival)
        .collect();
    let layouts = slice::from_raw_parts(layouts, many);
    guarded(|| {
        let found = placing::worth(ours, &rivals, layouts, seed, times);
        slice::from_raw_parts_mut(out, many).copy_from_slice(&found);
        many as i64
    })
}

/// Random legal moves for this many rounds, against itself in other hands: only to see
/// how fast the engine is. Returns the number of moves.
///
/// # Safety
/// `cards` must come from `cards_new`.
#[no_mangle]
pub unsafe extern "C" fn shop_speed(cards: *const Cards, rounds: i64, seed: u64) -> i64 {
    let cards = &*cards;
    guarded(|| {
        let mut luck = Luck::new(Chance::Seed(seed));
        let new = |n: u64| Shop::new(cards, None, Luck::new(Chance::Seed(seed ^ n)), 1000);
        let (mut one, mut other, mut count) = (new(1), new(2), 0);
        for round in 0..rounds {
            for shop in [&mut one, &mut other] {
                shop.next_round();
                for _ in 0..12 {
                    let moves = shop.moves();
                    if moves.is_empty() {
                        break;
                    }
                    shop.apply(moves[luck.pick(moves.len())]);
                    std::hint::black_box(state::shown(shop));
                    count += 1;
                }
                shop.picks.clear();
            }
            brawl(&mut one, &mut other, seed ^ round as u64, false);
        }
        count
    })
}

/// A new game, up to the first move. Without heroes, chance picks them.
///
/// # Safety
/// `heroes` must be `count` long, and `cards` must stay for as long as the game. Free it
/// with `game_free`.
#[no_mangle]
pub unsafe extern "C" fn game_new(
    cards: *const Cards,
    heroes: *const i64,
    count: usize,
    players: usize,
    seed: u64,
) -> *mut Game<'static> {
    let cards: &'static Cards = &*cards;
    let heroes = slice::from_raw_parts(heroes, count);
    let made = catch_unwind(|| {
        let heroes: Vec<usize> = heroes.iter().map(|&hero| hero as usize).collect();
        Game::new(cards, &heroes, players, seed)
    });
    made.map_or(std::ptr::null_mut(), |game| Box::into_raw(Box::new(game)))
}

/// The same game from here on, with other chances.
///
/// # Safety
/// `game` must come from `game_new` or `game_copy`. Free the copy too.
#[no_mangle]
pub unsafe extern "C" fn game_copy(game: *const Game<'static>, seed: u64) -> *mut Game<'static> {
    let game = &*game;
    let made = catch_unwind(AssertUnwindSafe(|| game.copy(seed)));
    made.map_or(std::ptr::null_mut(), |game| Box::into_raw(Box::new(game)))
}

/// # Safety
/// `game` must come from `game_new` or `game_copy` and not be used again, nor its shops.
#[no_mangle]
pub unsafe extern "C" fn game_free(game: *mut Game<'static>) {
    if !game.is_null() {
        drop(Box::from_raw(game));
    }
}

/// The shop of one player, or null. It belongs to the game: only look at it.
///
/// # Safety
/// `game` must come from `game_new` or `game_copy`.
#[no_mangle]
pub unsafe extern "C" fn game_shop(
    game: *const Game<'static>,
    seat: usize,
) -> *const Shop<'static> {
    let game = &*game;
    game.seats
        .get(seat)
        .map_or(std::ptr::null(), |seat| &seat.shop)
}

/// A copy of this shop for a player of a game, in place of the old one. The luck stays that
/// of the game.
///
/// # Safety
/// `game` must come from `game_new` or `game_copy`, and `shop` from `shop_new` or `shop_load`.
#[no_mangle]
pub unsafe extern "C" fn game_put(
    game: *mut Game<'static>,
    seat: usize,
    shop: *const Shop<'static>,
) -> i64 {
    let (game, mut new) = (&mut *game, (*shop).clone());
    guarded(|| {
        let seat = &mut game.seats[seat];
        std::mem::swap(&mut new.luck, &mut seat.shop.luck);
        seat.shop = new;
        0
    })
}

/// # Safety
/// `game` must come from `game_new` or `game_copy`.
#[no_mangle]
pub unsafe extern "C" fn game_apply(game: *mut Game<'static>, seat: usize, chosen: usize) -> i64 {
    let game = &mut *game;
    guarded(|| {
        game.apply(seat, chosen);
        0
    })
}

/// # Safety
/// `game` must come from `game_new` or `game_copy`, and `out` must have room for `room`
/// numbers.
#[no_mangle]
pub unsafe extern "C" fn game_state(game: *const Game<'static>, out: *mut i64, room: usize) -> i64 {
    let game = &*game;
    guarded(|| hand_over(&game.write(), out, room))
}

/// Moves for whoever is first of those who have to move, one after the other. Returns
/// how many were used before the game was over.
///
/// # Safety
/// `game` must come from `game_new` or `game_copy`, and `chosen` must be `count` long.
#[no_mangle]
pub unsafe extern "C" fn game_replay(
    game: *mut Game<'static>,
    chosen: *const i64,
    count: usize,
) -> i64 {
    let (game, chosen) = (&mut *game, slice::from_raw_parts(chosen, count));
    guarded(|| {
        for (used, &choice) in chosen.iter().enumerate() {
            let Some(seat) = game.waiting().next() else {
                return used as i64;
            };
            game.apply(seat, choice as usize);
        }
        count as i64
    })
}

/// A player that learned: `meanings` is a line for every card, see `meanings` in
/// fast_player.py. The weights come one table after the other.
///
/// # Safety
/// `text` must be `length` bytes and `weights` `count` numbers long, and `cards` must stay
/// for as long as the mind. Free it with `mind_free`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mind_new(
    cards: *const Cards,
    text: *const u8,
    length: usize,
    weights: *const f32,
    count: usize,
    vocabulary: usize,
    embedding: usize,
    first: usize,
    second: usize,
) -> *mut Mind<'static> {
    let cards: &'static Cards = &*cards;
    let text = slice::from_raw_parts(text, length);
    let weights = slice::from_raw_parts(weights, count);
    let made = catch_unwind(|| {
        let text = std::str::from_utf8(text).expect("text");
        let meanings = text.lines().map(state::meaning).collect();
        let sizes = Sizes {
            vocabulary,
            embedding,
            first,
            second,
        };
        Mind::new(cards, meanings, sizes, weights)
    });
    made.map_or(std::ptr::null_mut(), |mind| Box::into_raw(Box::new(mind)))
}

/// # Safety
/// `mind` must come from `mind_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn mind_free(mind: *mut Mind<'static>) {
    if !mind.is_null() {
        drop(Box::from_raw(mind));
    }
}

/// What a player remembers during a round. Free it with `turn_free`.
#[no_mangle]
pub extern "C" fn turn_new() -> *mut Turn {
    Box::into_raw(Box::default())
}

/// # Safety
/// `turn` must come from `turn_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn turn_free(turn: *mut Turn) {
    if !turn.is_null() {
        drop(Box::from_raw(turn));
    }
}

/// The player's move in a shop, by its number in the list of `shop_moves`.
///
/// # Safety
/// All must come from their `_new` functions, or the shop from `game_shop`.
#[no_mangle]
pub unsafe extern "C" fn mind_choose(
    mind: *const Mind<'static>,
    turn: *mut Turn,
    shop: *const Shop<'static>,
) -> i64 {
    let (mind, turn, shop) = (&*mind, &mut *turn, &*shop);
    guarded(|| number(shop, mind.choose(turn, shop)))
}

fn number(shop: &Shop, step: Move) -> i64 {
    let found = shop.moves().iter().position(|&legal| legal == step);
    found.expect("a legal move") as i64
}

/// The move for some option of `mind_think`, which the player then remembers.
///
/// # Safety
/// As for `mind_choose`.
#[no_mangle]
pub unsafe extern "C" fn mind_take(
    mind: *const Mind<'static>,
    turn: *mut Turn,
    shop: *const Shop<'static>,
    option: usize,
) -> i64 {
    let (mind, turn, shop) = (&*mind, &mut *turn, &*shop);
    guarded(|| {
        let choices = mind.think(turn, shop).choices;
        number(shop, mind.take(turn, shop, &choices[option]))
    })
}

/// What every option of `mind_think` is about: the way, then the places on the table of its
/// card and of its target, or -1. For a pick, the card is the number of what is offered.
///
/// # Safety
/// As for `mind_choose`, and `out` must have room for `room` numbers.
#[no_mangle]
pub unsafe extern "C" fn mind_options(
    mind: *const Mind<'static>,
    turn: *const Turn,
    shop: *const Shop<'static>,
    out: *mut i64,
    room: usize,
) -> i64 {
    let (mind, turn, shop) = (&*mind, &*turn, &*shop);
    guarded(|| {
        let place = |id| {
            let at = shop.items.iter().position(|item| item.id == id);
            at.map_or(-1, |at| at as i64)
        };
        let mut found = vec![];
        for choice in mind.think(turn, shop).choices {
            let [card, target] = choice.about().map(|id| id.map_or(-1, place));
            let card = match choice.way {
                Way::Pick => choice.step.item as i64,
                _ => card,
            };
            found.extend([choice.way as i64, card, target]);
        }
        hand_over(&found, out, room)
    })
}

/// 1 if the player has decided to end the turn, and only places are left to change.
///
/// # Safety
/// As for `mind_choose`.
#[no_mangle]
pub unsafe extern "C" fn turn_is_ending(turn: *const Turn, shop: *const Shop<'static>) -> i64 {
    (*turn).is_ending(&*shop) as i64
}

/// Says where everyone is to stand at the end of the turn: an arrangement of placing.rs.
///
/// # Safety
/// As for `mind_choose`, and `layout` must have 7 numbers.
#[no_mangle]
pub unsafe extern "C" fn turn_place(
    turn: *mut Turn,
    shop: *const Shop<'static>,
    layout: *const [i64; SLOTS],
) -> i64 {
    let (turn, shop, layout) = (&mut *turn, &*shop, &*layout);
    guarded(|| {
        turn.place(shop, layout);
        0
    })
}

/// All that a decision is made from, to compare: the number of options; what the network
/// sees of the state; the five bags of cards, each after its size; and for every option
/// what it sees, the card, the target, the score and the chance.
///
/// # Safety
/// As for `mind_choose`, and `out` must have room for `room` numbers.
#[no_mangle]
pub unsafe extern "C" fn mind_think(
    mind: *const Mind<'static>,
    turn: *const Turn,
    shop: *const Shop<'static>,
    out: *mut f32,
    room: usize,
) -> i64 {
    let (mind, turn, shop) = (&*mind, &*turn, &*shop);
    guarded(|| {
        let Thought {
            view,
            scores,
            chances,
            ..
        } = mind.think(turn, shop);
        let mut found = vec![scores.len() as f32];
        found.extend(view.state);
        for bag in &view.bags {
            found.push(bag.len() as f32);
            found.extend(bag.iter().map(|&card| card as f32));
        }
        for (at, row) in view.options.iter().enumerate() {
            found.extend(row);
            found.extend([view.cards[at] as f32, view.targets[at] as f32]);
            found.extend([scores[at], chances[at]]);
        }
        if found.len() > room {
            return NO_ROOM;
        }
        slice::from_raw_parts_mut(out, found.len()).copy_from_slice(&found);
        found.len() as i64
    })
}

/// Everyone plays with the same mind to the end of the game. Returns the number of moves.
///
/// # Safety
/// `mind` must come from `mind_new`, and `game` from `game_new` or `game_copy`.
#[no_mangle]
pub unsafe extern "C" fn mind_finish(mind: *const Mind<'static>, game: *mut Game<'static>) -> i64 {
    let (mind, game) = (&*mind, &mut *game);
    guarded(|| {
        let mut turns = vec![Turn::default(); game.seats.len()];
        let mut count = 0;
        loop {
            let Some(seat) = game.waiting().next() else {
                return count;
            };
            let step = mind.choose(&mut turns[seat], &game.seats[seat].shop);
            game.play(seat, step);
            count += 1;
        }
    })
}

/// Everyone plays with the same mind until the next round, or the end of the game. `loose`
/// decisions of a thousand are left to chance, by how likely the mind finds each option.
/// Returns the number of moves.
///
/// # Safety
/// As for `mind_finish`.
#[no_mangle]
pub unsafe extern "C" fn mind_round(
    mind: *const Mind<'static>,
    game: *mut Game<'static>,
    loose: usize,
    seed: u64,
) -> i64 {
    let (mind, game) = (&*mind, &mut *game);
    guarded(|| {
        // Nothing is remembered from an earlier round.
        let mut turns = vec![Turn::default(); game.seats.len()];
        let mut luck = Luck::new(Chance::Seed(seed));
        let (round, mut count) = (game.round, 0);
        while game.round == round {
            let Some(seat) = game.waiting().next() else {
                break;
            };
            let (turn, shop) = (&mut turns[seat], &game.seats[seat].shop);
            let step = if !turn.is_ending(shop) && luck.pick(1000) < loose {
                mind.wander(turn, shop, &mut luck)
            } else {
                mind.choose(turn, shop)
            };
            game.play(seat, step);
            count += 1;
        }
        count
    })
}

/// A search: `judge` has the weights of the judge, one table after the other, with `wide`
/// numbers in a layer. `boards` has the number of rounds, how many boards each has, and
/// then the boards as in `fight_run`, one side each; `ends` is what going out in each round
/// is worth.
///
/// # Safety
/// The lists must be as long as they say, and `cards` must stay for as long as the search.
/// Free it with `search_free`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn search_new(
    cards: *const Cards,
    judge: *const f32,
    weights: usize,
    vocabulary: usize,
    wide: usize,
    boards: *const i64,
    numbers: usize,
    ends: *const f64,
    rounds: usize,
) -> *mut Search<'static> {
    let cards: &'static Cards = &*cards;
    let judge = slice::from_raw_parts(judge, weights);
    let boards = slice::from_raw_parts(boards, numbers);
    let ends = slice::from_raw_parts(ends, rounds).to_vec();
    let made = catch_unwind(|| {
        let mut from = Reader(boards.iter());
        let counts: Vec<i64> = (0..from.next()).map(|_| from.next()).collect();
        let mut rival = || {
            let mut fighters = vec![];
            let side = from.side(cards, 1, &mut fighters);
            Rival { side, fighters }
        };
        let boards = counts
            .iter()
            .map(|&count| (0..count).map(|_| rival()).collect());
        let rivals = Rivals::new(boards.collect(), ends);
        Search::new(cards, Judge::new(vocabulary, wide, judge), rivals)
    });
    made.map_or(std::ptr::null_mut(), |search| {
        Box::into_raw(Box::new(search))
    })
}

/// # Safety
/// `search` must come from `search_new` and not be used again.
#[no_mangle]
pub unsafe extern "C" fn search_free(search: *mut Search<'static>) {
    if !search.is_null() {
        drop(Box::from_raw(search));
    }
}

/// Writes the value of every option in every world, a row for each option. `options` are
/// numbers in the list of `mind_think`; without any, all are tried. Returns how many
/// values there are. With `ends`, the judge is not asked: the shops go there, to be freed
/// with `shop_free`, or null for a knockout, and only those have a value.
///
/// # Safety
/// All must come from their `_new` functions, or the shop from `game_shop`. The lists must
/// be as long as they say, and `out` must have room for `room` numbers, as must `ends`
/// unless it is null.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn search_run(
    search: *const Search<'static>,
    mind: *const Mind<'static>,
    turn: *const Turn,
    shop: *const Shop<'static>,
    options: *const i64,
    count: usize,
    rounds: usize,
    worlds: *const u64,
    seeds: usize,
    out: *mut f64,
    ends: *mut *mut Shop<'static>,
    room: usize,
) -> i64 {
    let (search, mind, turn, shop) = (&*search, &*mind, &*turn, &*shop);
    let options = slice::from_raw_parts(options, count);
    let worlds = slice::from_raw_parts(worlds, seeds);
    guarded(|| {
        let options: Vec<usize> = options.iter().map(|&option| option as usize).collect();
        let lines = search.run(mind, turn, shop, &options, rounds, worlds);
        let size = lines.len();
        if size > room {
            return NO_ROOM;
        }
        let out = slice::from_raw_parts_mut(out, size);
        if ends.is_null() {
            for (out, end) in out.iter_mut().zip(lines) {
                *out = search.value(mind, &end);
            }
            return size as i64;
        }
        let ends = slice::from_raw_parts_mut(ends, size);
        for ((out, place), end) in out.iter_mut().zip(ends).zip(lines) {
            (*out, *place) = match end {
                End::Out(value) => (value, std::ptr::null_mut()),
                End::Next(shop) => (f64::NAN, Box::into_raw(shop)),
            };
        }
        size as i64
    })
}

/// Every option in every world as in `search_run`, but only up to the end of the turn. The
/// lines go to `out`, each to be used up by `line_finish` or freed with `line_free`.
///
/// # Safety
/// As for `search_run`; `out` must have room for `count` times `seeds` lines.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn search_start(
    search: *const Search<'static>,
    mind: *const Mind<'static>,
    turn: *const Turn,
    shop: *const Shop<'static>,
    options: *const i64,
    count: usize,
    worlds: *const u64,
    seeds: usize,
    out: *mut *mut Line<'static>,
) -> i64 {
    let (search, mind, turn, shop) = (&*search, &*mind, &*turn, &*shop);
    let options = slice::from_raw_parts(options, count);
    let worlds = slice::from_raw_parts(worlds, seeds);
    guarded(|| {
        let options: Vec<usize> = options.iter().map(|&option| option as usize).collect();
        let lines = search.start(mind, turn, shop, &options, worlds);
        let size = lines.len();
        let out = slice::from_raw_parts_mut(out, size);
        for (place, line) in out.iter_mut().zip(lines) {
            *place = Box::into_raw(Box::new(line));
        }
        size as i64
    })
}

/// The shop of a line. It belongs to the line: only look at it.
///
/// # Safety
/// `line` must come from `search_start` and not be used up.
#[no_mangle]
pub unsafe extern "C" fn line_shop(line: *const Line<'static>) -> *const Shop<'static> {
    &(*line).shop
}

/// As `turn_place`, for the turn of a line.
///
/// # Safety
/// As for `line_shop`, and `layout` must have 7 numbers.
#[no_mangle]
pub unsafe extern "C" fn line_place(line: *mut Line<'static>, layout: *const [i64; SLOTS]) -> i64 {
    let (line, layout) = (&mut *line, &*layout);
    guarded(|| {
        line.turn.place(&line.shop, layout);
        0
    })
}

/// Goes on to the start of the next round, and uses up the line. Writes the shop there, to
/// be freed with `shop_free`, or null for a knockout, whose value goes to `out`.
///
/// # Safety
/// All must come from their functions, and the line not be used again.
#[no_mangle]
pub unsafe extern "C" fn line_finish(
    search: *const Search<'static>,
    mind: *const Mind<'static>,
    line: *mut Line<'static>,
    out: *mut f64,
    end: *mut *mut Shop<'static>,
) -> i64 {
    let (search, mind, line) = (&*search, &*mind, *Box::from_raw(line));
    guarded(|| {
        (*out, *end) = match search.finish(mind, line, 1) {
            End::Out(value) => (value, std::ptr::null_mut()),
            End::Next(shop) => (f64::NAN, Box::into_raw(shop)),
        };
        0
    })
}

/// # Safety
/// `line` must come from `search_start` and not be used up or used again.
#[no_mangle]
pub unsafe extern "C" fn line_free(line: *mut Line<'static>) {
    if !line.is_null() {
        drop(Box::from_raw(line));
    }
}
