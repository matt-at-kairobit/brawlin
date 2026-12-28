//! The course of a fight: a port of brawlin/fight.py, which explains the rules.
//!
//! Characters live in one list and are known by their number in it. Whoever leaves the
//! board stays in the list, as the dead can still matter.

use crate::cards::{keyword, tribe, Card, Cards, Name, NAME_COUNT};
use crate::chance::{Chance, Luck};

pub const SLOTS: usize = 7;
pub const FRONT_ROW: usize = 4;
pub const FRONT: &[usize] = &[0, 1, 2, 3];
pub const BACK: &[usize] = &[4, 5, 6];
pub const EVERYWHERE: &[usize] = &[0, 1, 2, 3, 4, 5, 6];
const SURVIVOR: i64 = 1;
const GOLDEN_SURVIVOR: i64 = 3;
const MAX_ATTACKS: i64 = 400;
pub const NOBODY: usize = usize::MAX;

/// Who stands behind each slot.
pub fn behind(slot: usize) -> &'static [usize] {
    match slot {
        0 => &[4],
        1 => &[4, 5],
        2 => &[5, 6],
        3 => &[6],
        _ => &[],
    }
}

/// Whom a slot in the back supports.
pub fn in_front(slot: usize) -> &'static [usize] {
    match slot {
        4 => &[0, 1],
        5 => &[1, 2],
        6 => &[2, 3],
        _ => &[],
    }
}

/// Where a summoned character goes: this slot, to its right, to its left, then the
/// other row.
fn near(slot: usize) -> &'static [usize; SLOTS] {
    match slot {
        0 => &[0, 1, 2, 3, 4, 5, 6],
        1 => &[1, 2, 3, 0, 5, 4, 6],
        2 => &[2, 3, 1, 0, 6, 5, 4],
        3 => &[3, 2, 1, 0, 6, 5, 4],
        4 => &[4, 5, 6, 1, 0, 2, 3],
        5 => &[5, 6, 4, 2, 1, 0, 3],
        _ => &[6, 5, 4, 3, 2, 1, 0],
    }
}

#[derive(Clone, Debug)]
pub struct Fighter {
    pub card: usize,
    pub attack: i64,
    pub health: i64,
    pub slot: usize,
    pub tribes: u32,
    pub side: usize,
    /// The part others give for as long as they live.
    pub bonus: (i64, i64),
    pub dead: bool,
    pub starter: bool,
    /// Health without damage.
    pub full: i64,
    pub quest: i64,
    pub became: Option<usize>,
    pub reborn: bool,
    pub broken: bool,
    pub gained: (i64, i64),
    pub root: usize,
}

#[derive(Clone, Default, Debug)]
pub struct Spoils {
    pub gold: i64,
    pub offers: i64,
    pub monsters: i64,
    pub puffs: i64,
    pub discount: i64,
    pub lucky: i64,
    pub recruits: Vec<bool>,
    pub first_dead: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct InHand {
    pub card: usize,
    pub attack: i64,
    pub health: i64,
}

#[derive(Clone, Default, Debug)]
pub struct Used {
    pub phoenix: bool,
    pub reduplicator: bool,
    pub muerte: bool,
    pub mordred: bool,
}

#[derive(Clone, Debug)]
pub struct Side {
    pub level: i64,
    pub hero: Name,
    pub hero_card: Option<usize>,
    /// With how often each works.
    pub treasures: Vec<(usize, i64)>,
    pub spells: Vec<usize>,
    pub hand: Vec<InHand>,
    pub board: [usize; SLOTS],
    /// Those we started with.
    pub fighters: Vec<usize>,
    pub dead: Vec<usize>,
    /// How many died, also those who came back.
    pub fallen: i64,
    pub spoils: Spoils,
    /// Attack that The Chupacabra gave to all Monsters before this fight.
    pub monsters: i64,
    /// Upgraded so far, for Mihri.
    pub royals: i64,
    pub summoned: i64,
    /// Where and who attacked last.
    pub last: (i64, usize),
    pub angels: (bool, bool),
    pub used: Used,
    /// Tribes that all characters belong to.
    pub everyone: u32,
    counts: [u8; NAME_COUNT],
}

impl Side {
    pub fn new(
        cards: &Cards,
        level: i64,
        hero_card: Option<usize>,
        treasures: &[usize],
        spells: Vec<usize>,
        hand: Vec<InHand>,
    ) -> Side {
        let hero = hero_card.map_or(Name::Other, |hero| cards.all[hero].name);
        let mimic = |own: usize| {
            treasures
                .iter()
                .any(|&t| t != own && cards.all[t].name == Name::Mimic)
        };
        let mut counts = [0; NAME_COUNT];
        let treasures: Vec<_> = treasures
            .iter()
            .map(|&treasure| {
                let card = &cards.all[treasure];
                let mut times = 1 + mimic(treasure) as i64;
                if hero == Name::CelestialTiger && card.level <= 3 {
                    times *= 2;
                }
                counts[card.name as usize] += times as u8;
                (treasure, times)
            })
            .collect();
        let mut everyone = 0;
        if hero == Name::Beauty {
            everyone |= tribe::GOOD | tribe::EVIL;
        }
        if counts[Name::WorldTree as usize] > 0 {
            everyone |= tribe::ALL;
        }
        Side {
            level,
            hero,
            hero_card,
            treasures,
            spells,
            hand,
            board: [NOBODY; SLOTS],
            fighters: vec![],
            dead: vec![],
            fallen: 0,
            spoils: Spoils::default(),
            monsters: 0,
            royals: 0,
            summoned: 0,
            last: (-1, NOBODY),
            angels: (false, false),
            used: Used::default(),
            everyone,
            counts,
        }
    }

    /// How often a treasure works: twice with Mimic, for example.
    pub fn count(&self, treasure: Name) -> i64 {
        self.counts[treasure as usize] as i64
    }

    pub fn alive(&self, slots: &[usize]) -> Group {
        let mut group = Group::default();
        for &slot in slots {
            if self.board[slot] != NOBODY {
                group.push(self.board[slot]);
            }
        }
        group
    }

    pub fn full(&self) -> bool {
        !self.board.contains(&NOBODY)
    }

    pub fn empty(&self) -> bool {
        self.board.iter().all(|&who| who == NOBODY)
    }
}

/// Up to both boards full of characters, without asking for memory.
#[derive(Clone, Copy, Default)]
pub struct Group {
    who: [usize; 2 * SLOTS],
    len: usize,
}

impl Group {
    pub fn push(&mut self, who: usize) {
        self.who[self.len] = who;
        self.len += 1;
    }

    pub fn filter(self, wanted: impl Fn(usize) -> bool) -> Group {
        let mut group = Group::default();
        for &who in self.iter().filter(|&&who| wanted(who)) {
            group.push(who);
        }
        group
    }
}

impl std::ops::Deref for Group {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.who[..self.len]
    }
}

impl IntoIterator for Group {
    type Item = usize;
    type IntoIter = std::iter::Take<std::array::IntoIter<usize, { 2 * SLOTS }>>;
    fn into_iter(self) -> Self::IntoIter {
        self.who.into_iter().take(self.len)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Outcome {
    pub winner: Option<usize>,
    pub damage: i64,
    pub attacks: i64,
}

pub struct Fight<'a> {
    pub cards: &'a Cards,
    pub sides: [Side; 2],
    pub all: Vec<Fighter>,
    pub luck: Luck<'a>,
    active: usize,
    attacks: i64,
}

impl Fighter {
    /// As it starts a fight.
    pub fn new(card: usize, stats: (i64, i64), slot: usize, tribes: u32, side: usize) -> Self {
        Fighter {
            card,
            attack: stats.0,
            health: stats.1,
            slot,
            tribes,
            side,
            bonus: (0, 0),
            dead: false,
            starter: true,
            full: stats.1,
            quest: 0,
            became: None,
            reborn: false,
            broken: false,
            gained: (0, 0),
            root: NOBODY,
        }
    }
}

impl<'a> Fight<'a> {
    /// The fighters say which side they are on.
    pub fn new(
        cards: &'a Cards,
        mut sides: [Side; 2],
        mut all: Vec<Fighter>,
        luck: Luck<'a>,
    ) -> Self {
        for (who, fighter) in all.iter_mut().enumerate() {
            let side = &mut sides[fighter.side];
            fighter.root = who;
            fighter.tribes |= side.everyone;
            side.board[fighter.slot] = who;
            side.fighters.push(who);
        }
        let mut fight = Fight {
            cards,
            sides,
            all,
            luck,
            active: 0,
            attacks: 0,
        };
        for side in 0..2 {
            let board = fight.alive(side);
            let three = |wanted| {
                board
                    .iter()
                    .filter(|&&f| fight.all[f].tribes & wanted != 0)
                    .count()
                    >= 3
            };
            fight.sides[side].angels = (three(tribe::EVIL), three(tribe::GOOD));
            for f in board {
                fight.all[f].bonus = fight.bonus(f);
                fight.grown(f);
            }
        }
        fight
    }

    /// A side outside a fight, to see what bonuses its characters have. There may be
    /// others that are not on the board, with a slot beyond it.
    pub fn still(cards: &'a Cards, side: Side, mut all: Vec<Fighter>) -> Self {
        let mut sides = [side, Side::new(cards, 0, None, &[], vec![], vec![])];
        for (who, fighter) in all.iter_mut().enumerate() {
            fighter.tribes |= sides[0].everyone;
            if fighter.slot < SLOTS {
                sides[0].board[fighter.slot] = who;
                sides[0].fighters.push(who);
            }
        }
        let luck = Luck::new(Chance::Seed(0));
        Fight {
            cards,
            sides,
            all,
            luck,
            active: 0,
            attacks: 0,
        }
    }

    pub fn card(&self, f: usize) -> &'a Card {
        &self.cards.all[self.all[f].card]
    }

    pub fn name(&self, f: usize) -> Name {
        self.card(f).name
    }

    /// How many times an ability counts.
    pub fn copies(&self, f: usize) -> i64 {
        self.card(f).copies()
    }

    pub fn has(&self, f: usize, keyword: u32) -> bool {
        self.card(f).keywords & keyword != 0
    }

    pub fn is_a(&self, f: usize, tribe: u32) -> bool {
        self.all[f].tribes & tribe != 0
    }

    pub fn side(&self, f: usize) -> &Side {
        &self.sides[self.all[f].side]
    }

    pub fn alive(&self, side: usize) -> Group {
        self.sides[side].alive(EVERYWHERE)
    }

    /// Everyone still on the board next to this one, and itself if it is there.
    pub fn friends(&self, f: usize) -> Group {
        self.alive(self.all[f].side)
    }

    /// Attack and health for a copy of the dead: without what others gave it.
    pub fn remains(&self, f: usize) -> (i64, i64) {
        let f = &self.all[f];
        (f.attack - f.bonus.0, f.full - f.bonus.1)
    }

    pub fn pick(&mut self, options: &[usize]) -> usize {
        options[self.luck.pick(options.len())]
    }

    // The course of a fight

    pub fn run(&mut self) -> Outcome {
        let first = [self.goes_first(0), self.goes_first(1)];
        self.active = match first {
            [true, false] => 0,
            [false, true] => 1,
            _ => self.luck.pick(2),
        };
        self.start([self.active, 1 - self.active]);
        while !self.over() && self.attacks < MAX_ATTACKS && self.turn() {}
        self.outcome()
    }

    /// One attack by the side whose turn it is; false if nobody can attack.
    fn turn(&mut self) -> bool {
        for _ in 0..2 {
            let side = self.active;
            self.active = 1 - side;
            if let Some(attacker) = self.next_attacker(side) {
                self.sides[side].last = (self.all[attacker].slot as i64, attacker);
                self.attack(attacker);
                return true;
            }
        }
        false
    }

    fn over(&self) -> bool {
        self.sides.iter().any(Side::empty)
    }

    fn outcome(&self) -> Outcome {
        let (attacks, empty) = (self.attacks, [self.sides[0].empty(), self.sides[1].empty()]);
        if empty[0] == empty[1] {
            return Outcome {
                winner: None,
                damage: 0,
                attacks,
            };
        }
        let winner = empty[0] as usize;
        let worth = |f| {
            if self.card(f).golden {
                GOLDEN_SURVIVOR
            } else {
                SURVIVOR
            }
        };
        let points: i64 = self.alive(winner).into_iter().map(worth).sum();
        Outcome {
            winner: Some(winner),
            damage: self.sides[winner].level + points,
            attacks,
        }
    }

    fn next_attacker(&self, side: usize) -> Option<usize> {
        let able = self.alive(side).filter(|f| self.all[f].attack > 0);
        let (slot, last) = self.sides[side].last;
        let later = |&&f: &&usize| {
            let own = self.all[f].slot as i64;
            own > slot || (own == slot && f != last)
        };
        able.iter().find(later).or(able.first()).copied()
    }

    pub fn attack(&mut self, attacker: usize) {
        self.attack_side(attacker, 1 - self.all[attacker].side);
    }

    /// Cupid can make a character attack its own side.
    fn attack_side(&mut self, attacker: usize, enemies: usize) {
        let rows = match self.has(attacker, keyword::FLYING) {
            true => [BACK, FRONT],
            false => [FRONT, BACK],
        };
        let others = |row| self.sides[enemies].alive(row).filter(|f| f != attacker);
        let mut targets = others(rows[0]);
        if targets.is_empty() {
            targets = others(rows[1]);
        }
        if targets.is_empty() {
            return;
        }
        self.attacks += 1;
        let target = self.pick(&targets);
        let target = self.before_attack(attacker, target);
        let strength = self.all[attacker].attack;
        let mut hurt = Group::default();
        let mut hit = |fight: &mut Self, who, amount| {
            if fight.damage(who, amount, attacker) {
                hurt.push(who);
            }
        };
        let Fighter {
            attack: answer,
            health: before,
            ..
        } = self.all[target];
        let mut others = Group::default();
        if self.name(attacker) == Name::Doombreath {
            others = self.sides[enemies].alive(behind(self.all[target].slot));
        }
        hit(self, target, strength);
        for other in others {
            hit(self, other, strength);
        }
        let answered = !self.has(attacker, keyword::RANGED);
        if answered {
            hit(self, attacker, answer);
        }
        for _ in 0..=others.len() {
            self.dealt(attacker, strength);
        }
        if answered {
            self.dealt(target, answer);
        }
        let left = self.all[target].health;
        if self.name(attacker) == Name::Cupid && 0 < left && left < before {
            // Not if it was shielded.
            self.attack_side(target, enemies);
        }
        self.settle(&hurt, Some((attacker, target)));
        self.after_attack(attacker);
    }

    // Changes to the board

    /// Take health away. Deaths come later, in settle.
    pub fn damage(&mut self, f: usize, amount: i64, attacker: usize) -> bool {
        if self.all[f].dead || amount <= 0 {
            return false;
        }
        if !self.shielded(f, attacker) {
            self.all[f].health -= amount;
        }
        true // surviving counts even when shielded
    }

    /// React to damage: who survived, who died, and what follows from that.
    pub fn settle(&mut self, hurt: &[usize], blow: Option<(usize, usize)>) {
        for &f in hurt {
            if self.all[f].health > 0 && !self.all[f].dead {
                self.survived(f);
            }
        }
        let slain = blow.filter(|&(_, target)| self.all[target].health <= 0);
        let mut first = true;
        loop {
            let mut dying = Group::default();
            let fallen = |f: &usize| self.all[*f].health <= 0;
            let fallen: Vec<usize> = (0..2)
                .flat_map(|side| self.alive(side))
                .filter(fallen)
                .collect();
            if fallen.is_empty() {
                break;
            }
            // The one attacked goes first, unless Cupid made it do this to its own side.
            let same = |a: usize, b: usize| self.all[a].side == self.all[b].side;
            let ahead = blow
                .map(|(by, target)| if same(by, target) { by } else { target })
                .filter(|t| first && fallen.contains(t));
            for f in ahead
                .into_iter()
                .chain(fallen.into_iter().filter(|&f| Some(f) != ahead))
            {
                dying.push(f);
            }
            for &f in dying.iter() {
                let fighter = &mut self.all[f];
                fighter.dead = true;
                let side = &mut self.sides[fighter.side];
                side.board[fighter.slot] = NOBODY;
                side.dead.push(f);
                side.fallen += 1;
            }
            self.refresh();
            if let (true, Some((attacker, target))) = (first, slain) {
                self.slew(attacker, target);
            }
            first = false;
            for f in dying {
                self.died(f);
            }
        }
        if let Some((_, target)) = slain {
            self.avenge(target);
        }
    }

    /// A bonus that stays for the rest of the fight, or for good. The dead get it too,
    /// which counts for what they leave behind.
    pub fn give(&mut self, f: usize, attack: i64, health: i64, lasting: bool) {
        let (attack, health) = self.doubled(f, attack, health);
        let fighter = &mut self.all[f];
        fighter.attack = (fighter.attack + attack).max(0);
        fighter.health += health;
        fighter.full += health;
        if lasting {
            let root = fighter.root;
            let gained = &mut self.all[root].gained;
            *gained = (gained.0 + attack, gained.1 + health);
        }
        self.grown(f);
        self.echo(f, attack, health);
        self.refresh();
    }

    /// Bring bonuses up to date with who is alive and where.
    pub fn refresh(&mut self) {
        for side in 0..2 {
            for f in self.alive(side) {
                let new = self.bonus(f);
                let fighter = &mut self.all[f];
                let (attack, health) = (new.0 - fighter.bonus.0, new.1 - fighter.bonus.1);
                if attack == 0 && health == 0 {
                    continue;
                }
                fighter.bonus = new;
                fighter.attack = (fighter.attack + attack).max(0);
                fighter.full += health;
                self.grown(f);
                self.echo(f, attack, health);
                let fighter = &mut self.all[f];
                if health > 0 {
                    fighter.health += health;
                } else if fighter.health > 0 {
                    // Losing a bonus does not kill.
                    fighter.health = fighter.health.min(fighter.full).max(1);
                }
            }
        }
    }

    /// Put a new character on the board, at this slot or near it.
    pub fn summon(
        &mut self,
        side: usize,
        card: usize,
        slot: usize,
        stats: Option<(i64, i64)>,
    ) -> Option<usize> {
        let owner = &mut self.sides[side];
        let free = *near(slot)
            .iter()
            .find(|&&slot| owner.board[slot] == NOBODY)?;
        let new = self.all.len();
        owner.board[free] = new;
        owner.summoned += 1;
        self.add(card, side, free, stats, new, false);
        let more = self.sides[side].monsters + self.sides[side].spoils.monsters;
        if more > 0 && self.is_a(new, tribe::MONSTER) {
            self.give(new, more, 0, false); // also those that come back
        }
        self.refresh();
        self.summoned(new);
        Some(new)
    }

    /// Replace a character. The new one starts afresh.
    pub fn transform(
        &mut self,
        old: usize,
        card: usize,
        stats: Option<(i64, i64)>,
        bonus: (i64, i64),
    ) -> usize {
        let (side, slot, root) = (self.all[old].side, self.all[old].slot, self.all[old].root);
        let new = self.all.len();
        self.add(card, side, slot, stats, root, true);
        self.all[new].bonus = bonus;
        self.all[old].dead = true;
        let owner = &mut self.sides[side];
        owner.board[slot] = new;
        if owner.last.1 == old {
            owner.last = (slot as i64, new);
        }
        self.refresh();
        new
    }

    fn add(
        &mut self,
        card: usize,
        side: usize,
        slot: usize,
        stats: Option<(i64, i64)>,
        root: usize,
        starter: bool,
    ) {
        let known = &self.cards.all[card];
        let stats = stats.unwrap_or((known.attack, known.health));
        let tribes = known.tribes | self.sides[side].everyone;
        let new = Fighter {
            starter,
            root,
            ..Fighter::new(card, stats, slot, tribes, side)
        };
        self.all.push(new);
    }
}
