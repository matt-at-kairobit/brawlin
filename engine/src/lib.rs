//! The game engine of brawlin, compiled. brawlin/fast.py talks to it; the Python engine
//! has the same rules and stays the one to compare with. See docs/fast-engine.md.

pub mod abilities;
pub mod cards;
pub mod chance;
pub mod fight;

use cards::Cards;
use chance::{Chance, Luck};
use fight::{Fight, Fighter, InHand, Outcome, Side, NOBODY, SLOTS};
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
        let sides = [0, 1].map(|side| {
            let level = from.next();
            let hero = Some(from.next())
                .filter(|&hero| hero >= 0)
                .map(|hero| hero as usize);
            let (treasures, spells) = (from.list(cards), from.list(cards));
            let hand = (0..from.next())
                .map(|_| InHand {
                    card: from.card(cards),
                    attack: from.next(),
                    health: from.next(),
                })
                .collect();
            for _ in 0..from.next() {
                let fighter = Fighter {
                    card: from.card(cards),
                    attack: from.next(),
                    health: from.next(),
                    slot: from.next() as usize,
                    tribes: from.next() as u32,
                    full: from.next(),
                    quest: from.next(),
                    side,
                    bonus: (0, 0),
                    dead: false,
                    starter: true,
                    became: None,
                    reborn: false,
                    broken: false,
                    gained: (0, 0),
                    root: NOBODY,
                };
                assert!(fighter.slot < SLOTS, "no such slot");
                fighters.push(fighter);
            }
            Side::new(cards, level, hero, &treasures, spells, hand)
        });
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
        out.extend([
            spoils.discount,
            spoils.lucky,
            side.dead.len() as i64,
            side.summoned,
        ]);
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
        let found = write(&fight, outcome);
        if found.len() > room {
            return NO_ROOM;
        }
        slice::from_raw_parts_mut(out, found.len()).copy_from_slice(&found);
        found.len() as i64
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
