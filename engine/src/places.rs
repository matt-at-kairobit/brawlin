//! Where each character stands in a fight: a port of brawlin/positions.py, which explains
//! the rules.

use crate::cards::{keyword, Cards};
use crate::rate::{supported, Meaning};
use std::cmp::Reverse;

const FRONT: usize = 4;
const BACK: [usize; 3] = [4, 5, 6];
const SLAY_POINTS: f64 = 6.0;

#[derive(Clone, Copy, Debug)]
pub struct Standing {
    pub card: usize,
    pub attack: i64,
    pub health: i64,
    pub tribes: u32,
    pub slot: usize,
}

struct Places<'a> {
    cards: &'a Cards,
    meanings: &'a [Meaning],
    units: Vec<Standing>,
}

/// The slot for each of these, which must come in the order they stand in.
pub fn arrange(cards: &Cards, meanings: &[Meaning], units: Vec<Standing>) -> Vec<usize> {
    let mut places = Places {
        cards,
        meanings,
        units,
    };
    places.forget_supports();
    let mut back = places.sheltered();
    let count = places.units.len();
    let mut front: Vec<usize> = (0..count).filter(|unit| !back.contains(unit)).collect();
    front.sort_by_key(|&unit| places.turn(unit));
    if front.is_empty() && !back.is_empty() {
        // Someone has to. The first of the best.
        let rank = |&&unit: &&usize| {
            (
                !places.has(unit, keyword::SUPPORT),
                places.units[unit].health,
            )
        };
        let first = *back.iter().rev().max_by_key(rank).expect("someone");
        front.push(first);
        back.retain(|&unit| unit != first);
    }
    if back.len() < BACK.len() {
        // One that slays is better off behind the others than second or third in front.
        let slays =
            |unit: &usize| places.has(*unit, keyword::SLAY) && !places.has(*unit, keyword::FLYING);
        let most = front.len().saturating_sub(FRONT).max(1);
        let slayers: Vec<usize> = front
            .iter()
            .skip(1)
            .copied()
            .filter(slays)
            .take(most)
            .collect();
        front.retain(|unit| !slayers.contains(unit));
        back.extend(slayers);
    }
    if front.len() > FRONT {
        back.extend(front.split_off(FRONT));
    }
    let mut slots = vec![0; count];
    for (slot, &unit) in front.iter().enumerate() {
        slots[unit] = slot;
    }
    for (&unit, slot) in back.iter().zip(places.behind(&back, &front)) {
        slots[unit] = slot;
    }
    slots
}

impl Places<'_> {
    fn has(&self, unit: usize, wanted: u32) -> bool {
        self.cards.all[self.units[unit].card].keywords & wanted != 0
    }

    /// What its Support is worth to a character in front of it.
    fn helps(&self, unit: usize, other: usize) -> f64 {
        if unit == other || !self.has(unit, keyword::SUPPORT) {
            return 0.0;
        }
        let (card, tribes) = (self.units[unit].card, self.units[other].tribes);
        let meaning = &self.meanings[card];
        let Some(bonus) = self.cards.all[card].support else {
            let (whom, points) = meaning.other_support;
            return if whom.helps(tribes) { points } else { 0.0 };
        };
        let mut points = 0.0;
        if bonus.helps(tribes) {
            points = (bonus.attack + bonus.health) as f64;
        }
        if meaning.double_slay && self.has(other, keyword::SLAY) {
            points += SLAY_POINTS;
        }
        points
    }

    /// Attack without what it gets from its place now, which may change.
    fn forget_supports(&mut self) {
        for slot in BACK {
            let giver = self.units.iter().position(|unit| unit.slot == slot);
            let Some(giver) = giver.filter(|&giver| self.has(giver, keyword::SUPPORT)) else {
                continue;
            };
            let Some(bonus) = self.cards.all[self.units[giver].card].support else {
                continue;
            };
            for unit in &mut self.units {
                if supported(slot).contains(&unit.slot) && bonus.helps(unit.tribes) {
                    unit.attack -= bonus.attack;
                }
            }
        }
    }

    /// Who has a claim to the back row, the best claims first.
    fn sheltered(&self) -> Vec<usize> {
        let claim = |unit: usize| {
            let others = (0..self.units.len())
                .filter(|&other| other != unit && !self.has(other, keyword::SUPPORT));
            let mut worth: Vec<f64> = others.map(|other| self.helps(unit, other)).collect();
            worth.sort_by(|a, b| b.total_cmp(a));
            let worth: f64 = worth.iter().take(2).sum();
            let attack = self.units[unit].attack as f64;
            if worth != 0.0 {
                (3, worth)
            } else if self.meanings[self.units[unit].card].fragile {
                (2, attack)
            } else if self.has(unit, keyword::RANGED) && !self.has(unit, keyword::FLYING) {
                (1, attack)
            } else {
                (0, 0.0)
            }
        };
        let mut claims: Vec<((i32, f64), bool, usize)> = (0..self.units.len())
            .map(|unit| (claim(unit), self.units[unit].slot >= FRONT, unit))
            .filter(|((rank, _), ..)| *rank != 0)
            .collect();
        claims.sort_by(|((a, x), here, _), ((b, y), there, _)| {
            b.cmp(a).then(y.total_cmp(x)).then(there.cmp(here))
        });
        claims
            .into_iter()
            .take(BACK.len())
            .map(|(.., unit)| unit)
            .collect()
    }

    /// The order in the front row: who attacks first.
    fn turn(&self, unit: usize) -> (usize, Reverse<i64>) {
        let first = [keyword::FLYING, keyword::RANGED, keyword::SLAY];
        let place = first.iter().position(|&wanted| self.has(unit, wanted));
        (
            place.unwrap_or(first.len()),
            Reverse(self.units[unit].attack),
        )
    }

    /// Supports where they help most, and otherwise those that slay attack first.
    fn behind(&self, back: &[usize], front: &[usize]) -> Vec<usize> {
        let mut best: Option<((f64, i64, usize), Vec<usize>)> = None;
        for order in orders(back.len()) {
            let (mut helped, mut early, mut stay) = (0.0, 0, 0);
            for (&unit, &slot) in back.iter().zip(&order) {
                let covered = supported(slot).iter().filter_map(|&slot| front.get(slot));
                helped += covered.map(|&other| self.helps(unit, other)).sum::<f64>();
                let wish = match unit {
                    _ if self.has(unit, keyword::SLAY) => 2,
                    _ if self.has(unit, keyword::RANGED) => 1,
                    _ => 0,
                };
                let attack = self.units[unit].attack.min(99);
                early += (100 * wish + attack) * (BACK[2] - slot) as i64;
                stay += (self.units[unit].slot == slot) as usize;
            }
            let worth = (helped, early, stay);
            if best.as_ref().is_none_or(|(most, _)| worth > *most) {
                best = Some((worth, order));
            }
        }
        best.expect("too many in the back row").1
    }
}

/// Every way to put this many into the back row.
fn orders(count: usize) -> Vec<Vec<usize>> {
    let mut found = vec![vec![]];
    for _ in 0..count {
        found = found
            .iter()
            .flat_map(|order: &Vec<usize>| {
                let free = BACK.into_iter().filter(|slot| !order.contains(slot));
                free.map(|slot| [&order[..], &[slot]].concat())
                    .collect::<Vec<_>>()
            })
            .collect();
    }
    found
}
