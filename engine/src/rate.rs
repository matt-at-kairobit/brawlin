//! How strong characters are: a port of brawlin/evaluate.py, which explains it. What card
//! texts say comes from fast_player.py as numbers, so that only Python reads them.

use crate::cards::{keyword, Aura, Cards, Kind};
use crate::fight::SLOTS;

const SUPPORTED: [(usize, [usize; 2]); 3] = [(4, [0, 1]), (5, [1, 2]), (6, [2, 3])];
const RANGED: f64 = 0.9;
const TREASURE_LEVEL: f64 = 0.023;

/// The slots in front of one in the back row.
pub fn supported(slot: usize) -> &'static [usize] {
    SUPPORTED
        .iter()
        .find(|(back, _)| *back == slot)
        .map_or(&[], |(_, front)| front)
}

#[derive(Clone, Copy, Debug)]
pub struct Blessing {
    /// For all our characters, not for one.
    pub all: bool,
    pub bonus: Aura,
    /// How much of it counts: less if it lasts one fight.
    pub worth: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Change {
    pub levels: i64,
    /// Tribes that the new character must have.
    pub tribes: u32,
    pub extra: (i64, i64),
}

/// What goes when a character stops having its own text.
#[derive(Clone, Copy, Debug)]
pub enum Own {
    Nothing,
    Everything,
    IfHurt(i64, i64),
    ForTreasures(i64, i64),
}

/// What the text of a card means to the players.
#[derive(Clone, Debug)]
pub struct Meaning {
    /// Points for its ability, with and without the tribes it needs next to it.
    pub helped: f64,
    pub idle: f64,
    pub needs: u32,
    pub blessing: Option<Blessing>,
    /// Its text says that it transforms something.
    pub transforms: bool,
    pub change: Option<Change>,
    pub own: Own,
    /// For a Support without a plain bonus: whom it helps, and what that is worth.
    pub other_support: (Aura, f64),
    pub double_slay: bool,
    pub fragile: bool,
    /// What the network calls it.
    pub number: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub card: usize,
    pub attack: i64,
    pub health: i64,
    pub tribes: u32,
    pub slot: Option<usize>,
}

impl Unit {
    fn raised(self, attack: i64, health: i64) -> Unit {
        let (attack, health) = ((self.attack + attack).max(0), (self.health + health).max(0));
        Unit {
            attack,
            health,
            ..self
        }
    }
}

fn apply(units: &mut [Unit], bonus: Option<Aura>, sign: i64) {
    let Some(bonus) = bonus else { return };
    for unit in units.iter_mut().filter(|unit| bonus.helps(unit.tribes)) {
        *unit = unit.raised(sign * bonus.attack, sign * bonus.health);
    }
}

pub struct Rate<'a> {
    pub cards: &'a Cards,
    pub meanings: &'a [Meaning],
}

/// What it has to know of a player besides the board.
#[derive(Clone, Copy)]
pub struct Around {
    pub health: i64,
    pub treasures: i64,
}

impl Rate<'_> {
    /// Strength of one character. `others` are the tribes next to it.
    pub fn character(&self, unit: &Unit, others: u32) -> f64 {
        let meaning = &self.meanings[unit.card];
        let mut points = 2.0 * ((unit.attack * unit.health) as f64).sqrt();
        if self.cards.all[unit.card].keywords & keyword::RANGED != 0 {
            points += RANGED * unit.attack as f64;
        }
        let served = meaning.needs == 0 || meaning.needs & others != 0;
        points + if served { meaning.helped } else { meaning.idle }
    }

    /// Strength of these characters together.
    pub fn strength(&self, units: &[Unit]) -> f64 {
        let all = units.iter().enumerate().map(|(at, unit)| {
            let others = units.iter().enumerate().filter(|&(other, _)| other != at);
            self.character(unit, others.fold(0, |all, (_, other)| all | other.tribes))
        });
        all.fold(0.0, |sum, points| sum + points)
    }

    /// Strength that a character or treasure adds to the board.
    pub fn gain(&self, units: &[Unit], new: &Unit) -> f64 {
        let (card, before) = (&self.cards.all[new.card], self.strength(units));
        if card.kind == Kind::Treasure {
            let mut after = units.to_vec();
            apply(&mut after, card.aura, 1);
            return self.strength(&after) - before + self.level_points(new.card, units, before);
        }
        if units.len() < SLOTS {
            return self.strength(&self.with(units.to_vec(), new)) - before;
        }
        (0..units.len())
            .map(|gone| self.strength(&self.with(self.without(units, gone), new)) - before)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Strength from taking a treasure in place of one we have.
    pub fn trade(&self, units: &[Unit], new: usize, old: usize) -> f64 {
        let (before, mut after) = (self.strength(units), units.to_vec());
        apply(&mut after, self.cards.all[old].aura, -1);
        apply(&mut after, self.cards.all[new].aura, 1);
        let mut gain = self.strength(&after) - before;
        gain += self.level_points(new, units, before);
        gain - self.level_points(old, units, before)
    }

    fn level_points(&self, treasure: usize, units: &[Unit], strength: f64) -> f64 {
        let card = &self.cards.all[treasure];
        if card
            .aura
            .is_some_and(|bonus| !units.iter().any(|unit| bonus.helps(unit.tribes)))
        {
            return 0.0;
        }
        TREASURE_LEVEL * card.level as f64 * strength
    }

    fn with(&self, mut units: Vec<Unit>, new: &Unit) -> Vec<Unit> {
        let card = &self.cards.all[new.card];
        apply(&mut units, card.aura, 1);
        if card.support.is_some() {
            let mut raised: Vec<(f64, usize, Unit)> = units
                .iter()
                .enumerate()
                .map(|(at, unit)| {
                    let mut better = [*unit];
                    apply(&mut better, card.support, 1);
                    let [better] = better;
                    (
                        self.character(&better, 0) - self.character(unit, 0),
                        at,
                        better,
                    )
                })
                .collect();
            raised.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, at, better) in raised.iter().rev().take(2) {
                units[at] = better;
            }
        }
        units.push(*new);
        units
    }

    fn without(&self, units: &[Unit], gone: usize) -> Vec<Unit> {
        let left = &units[gone];
        let card = &self.cards.all[left.card];
        let mut rest = [&units[..gone], &units[gone + 1..]].concat();
        apply(&mut rest, card.aura, -1);
        let helped = left.slot.map_or(&[][..], supported);
        for unit in &mut rest {
            if unit.slot.is_some_and(|slot| helped.contains(&slot)) {
                apply(std::slice::from_mut(unit), card.support, -1);
            }
        }
        rest
    }

    /// Strength a spell adds, if its text says. The target counts if it is on the board.
    pub fn spell_gain(&self, spell: usize, units: &[Unit], target: Option<&Unit>) -> Option<f64> {
        let Blessing { all, bonus, worth } = self.meanings[spell].blessing?;
        let before = self.strength(units);
        let raised = |unit: &Unit| unit.raised(bonus.attack, bonus.health);
        let after = if all {
            self.strength(&units.iter().map(raised).collect::<Vec<_>>())
        } else {
            let aimed = |unit: &Unit| {
                bonus.helps(unit.tribes) && target.is_none_or(|t| t.slot == unit.slot)
            };
            let options = (0..units.len()).filter(|&at| aimed(&units[at])).map(|at| {
                let mut after = units.to_vec();
                after[at] = raised(&after[at]);
                self.strength(&after)
            });
            options.reduce(f64::max).unwrap_or(before)
        };
        Some(worth * (after - before))
    }

    /// Strength the target gains on average from a spell that transforms it. `others`
    /// are the tribes of those on the board besides it.
    pub fn transform_gain(
        &self,
        spell: usize,
        old: &Unit,
        others: u32,
        around: Around,
    ) -> Option<f64> {
        let change = self.meanings[spell]
            .change
            .expect("a spell that transforms");
        let card = &self.cards.all[old.card];
        let level = card.level + change.levels;
        let lost = self.own_bonus(old, around);
        let grown = (
            old.attack - card.attack - lost.0 + change.extra.0,
            old.health - card.health - lost.1 + change.extra.1,
        );
        let (mut sum, mut count) = (0.0, 0);
        for &new in &self.cards.pool[card.golden as usize] {
            let known = &self.cards.all[new];
            if known.level != level || known.tribes & change.tribes != change.tribes {
                continue;
            }
            let (attack, health, tribes) = (known.attack, known.health, known.tribes);
            let unit = Unit {
                card: new,
                attack,
                health,
                tribes,
                slot: None,
            };
            sum += self.character(&unit.raised(grown.0, grown.1), others);
            count += 1;
        }
        (count > 0).then(|| sum / count as f64 - self.character(old, others))
    }

    fn own_bonus(&self, unit: &Unit, around: Around) -> (i64, i64) {
        let card = &self.cards.all[unit.card];
        let everything = (
            (unit.attack - card.attack).max(0),
            (unit.health - card.health).max(0),
        );
        let (attack, health, times) = match self.meanings[unit.card].own {
            Own::Nothing => return (0, 0),
            Own::Everything => return everything,
            Own::IfHurt(attack, health) => (attack, health, (around.health <= 20) as i64),
            Own::ForTreasures(attack, health) => (attack, health, around.treasures),
        };
        (
            (attack * times).min(everything.0),
            (health * times).min(everything.1),
        )
    }
}
