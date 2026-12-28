//! What it is worth to stand in certain places: the same board, arranged in different
//! ways, fights the same rivals with the same luck. See brawlin/placing.py.

use crate::chance::{Chance, Luck};
use crate::fight::{Fight, SLOTS};
use crate::shop::{Shop, Zone};

pub const NOBODY_HERE: i64 = -1;

/// Fights won minus fights lost, on average, for each arrangement. It says for every slot
/// who stands there: a character by its place among those on the board, or nobody.
pub fn worth(
    ours: &Shop,
    rivals: &[&Shop],
    layouts: &[[i64; SLOTS]],
    seed: u64,
    times: u64,
) -> Vec<f64> {
    let board: Vec<usize> = (0..ours.items.len())
        .filter(|&at| ours.items[at].zone == Zone::Character)
        .collect();
    let rivals: Vec<_> = rivals.iter().map(|rival| rival.side(1)).collect();
    let mut shop = ours.clone();
    let mut found = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let placed = layout.iter().filter(|&&who| who != NOBODY_HERE).count();
        assert!(placed == board.len(), "someone is missing");
        for (slot, &who) in layout.iter().enumerate() {
            if who != NOBODY_HERE {
                shop.items[board[who as usize]].slot = slot;
            }
        }
        let (side, fighters) = shop.side(0);
        let mut points = 0i64;
        for (n, (rival, more)) in rivals.iter().enumerate() {
            for time in 0..times {
                let number = (n as u64) << 32 | time;
                let own = seed ^ number.wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let mut all = fighters.clone();
                all.extend(more.iter().cloned());
                let sides = [side.clone(), rival.clone()];
                let luck = Luck::new(Chance::Seed(own));
                points += match Fight::new(ours.cards, sides, all, luck).run().winner {
                    Some(0) => 1,
                    Some(_) => -1,
                    None => 0,
                };
            }
        }
        found.push(points as f64 / (rivals.len() as u64 * times).max(1) as f64);
    }
    found
}
