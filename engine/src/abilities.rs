//! What each card does in a fight: a port of brawlin/abilities.py, in the same order.
//! Chance has to be asked in the same order too, or the engines cannot be compared.

use crate::cards::{keyword, tribe, Card, Name};
use crate::fight::{
    behind, in_front, Fight, Group, BACK, EVERYWHERE, FRONT, FRONT_ROW, NOBODY, SLOTS,
};

#[derive(Clone, Copy, PartialEq)]
enum Source {
    Fighter(usize),
    Treasure(Name, i64), // and how often it works
}

/// What happens when a character kills the one it attacked.
#[derive(Clone, Copy)]
enum Slay {
    Own,
    Grow(i64, i64),
    LastBreath,
}

fn starts(name: Name) -> bool {
    use Name::*;
    matches!(
        name,
        KingArthur | HeartwoodGuardian | RobinWood | AshwoodElm | Lordy
    )
}

fn starts_treasure(name: Name) -> bool {
    use Name::*;
    matches!(
        name,
        RingOfMeteors | UglyGoslingHelm | IvoryOwl | RoundTable | JumpingBeans
    )
}

fn starts_spell(name: Name) -> bool {
    use Name::*;
    matches!(
        name,
        FallingStars
            | Earthquake
            | LightningBolt
            | Smite
            | Fireball
            | Shrivel
            | PoisonApple
            | Fog
            | Pigomorph
            | ToilAndTrouble
    )
}

fn breathes(name: Name) -> bool {
    use Name::*;
    matches!(
        name,
        BlackCat
            | PrincessPeep
            | ThreeBigPigs
            | BabyBear
            | PapaBear
            | Romeo
            | FriendlySpirit
            | GoodBoy
            | EmpressPea
            | WretchedMummy
            | PuffPuff
            | BabyPuff
            | GreatPumpkin
            | Wombats
            | TweedleDee
            | PrizedPig
            | Lucky
    )
}

impl Fight<'_> {
    fn count(&self, f: usize, treasure: Name) -> i64 {
        self.side(f).count(treasure)
    }

    fn is_hero(&self, f: usize, hero: Name) -> bool {
        self.side(f).hero == hero
    }

    fn enemies(&self, f: usize) -> usize {
        1 - self.all[f].side
    }

    fn front(&self, f: usize) -> bool {
        self.all[f].slot < FRONT_ROW
    }

    fn back(&self, f: usize) -> bool {
        (FRONT_ROW..SLOTS).contains(&self.all[f].slot)
    }

    // Bonuses that last for as long as whoever gives them

    /// What others on the board, treasures and the hero give a character now.
    pub fn bonus(&self, f: usize) -> (i64, i64) {
        let (me, side) = (&self.all[f], self.side(f));
        let (mut attack, mut health) = (0, 0);
        let mut add = |bonus: (i64, i64), times: i64| {
            attack += bonus.0 * times;
            health += bonus.1 * times;
        };
        for other in side.alive(EVERYWHERE) {
            if let Some(found) = &self.card(other).aura {
                if other != f && found.helps(me.tribes) {
                    add((found.attack, found.health), 1);
                }
            }
        }
        if self.front(f) {
            let horn = side.count(Name::HornOfOlympus) > 0;
            let slots = if horn { BACK } else { behind(me.slot) };
            let mut times = 1 + side.count(Name::EvilEye);
            if self.name(f) == Name::EmpressPea {
                times += self.copies(f);
            }
            for other in side.alive(slots) {
                let found = &self.card(other).support;
                let helped = found.as_ref().is_none_or(|found| found.helps(me.tribes));
                if let (Some(found), true) = (found, helped) {
                    add((found.attack, found.health), times);
                }
                if helped && side.hero == Name::Pup && self.has(other, keyword::SUPPORT) {
                    add((2, 1), times);
                }
            }
        }
        for &(treasure, times) in &side.treasures {
            let card = &self.cards.all[treasure];
            add(self.constant(card, f), times);
            if card.name == Name::SwordOfFireAndIce {
                add((6 * self.back(f) as i64, 6 * self.front(f) as i64), times);
            }
        }
        if self.name(f) == Name::Crafty {
            add((2, 2), self.copies(f) * side.treasures.len() as i64);
        }
        if let Some(hero) = side.hero_card {
            add(self.constant(&self.cards.all[hero], f), 1);
            if side.hero == Name::FallenAngel {
                add((2 * side.angels.0 as i64, 2 * side.angels.1 as i64), 1);
            }
            if side.hero == Name::Mihri && self.is_a(f, tribe::ROYAL) {
                add((side.royals, 2 * side.royals), 1);
            }
        }
        if me.slot < SLOTS {
            for each in &self.sides {
                add((5, 0), each.count(Name::EyeOfAres));
            }
        }
        self.doubled(f, attack, health)
    }

    /// Treasures and heroes: who gets the bonus, attack, health.
    fn constant(&self, card: &Card, f: usize) -> (i64, i64) {
        use Name::*;
        let leader = self.all[f].slot == 0;
        let started = self.side(f).fighters.len() + (self.all[f].slot >= SLOTS) as usize;
        let (applies, attack, health) = match card.name {
            NobleSteed => (self.has(f, keyword::QUEST), 1, 1),
            CloakOfTheAssassin => (self.slays(f), 3, 3),
            Sting => (leader, 10, 0),
            HauntedHelm => (leader, 0, 10),
            MagicSword => (leader, 100, 0),
            TellTaleQuiver => (self.has(f, keyword::RANGED) && self.back(f), 3, 3),
            CorruptedHeartwood => (self.is_a(f, tribe::ANIMAL | tribe::TREANT), 1, 0),
            MonkeysPaw => (started < 7, 5, 5),
            ShepherdsSling => (self.card(f).level <= 3, 1, 1),
            NeedleNoseDaggers => (true, 2, 0),
            SingingSword => (self.front(f), 15, 0),
            EasterEgg | Fates => (self.card(f).golden, 3, 3),
            FairyQueensWand => (true, 7, 7),
            JacksGiant => (self.front(f), 0, 2),
            TrophyHunter => (self.has(f, keyword::LAST_BREATH), 2, 0),
            _ => match &card.aura {
                Some(found) => (found.helps(self.all[f].tribes), found.attack, found.health),
                None => return (0, 0),
            },
        };
        if applies {
            (attack, health)
        } else {
            (0, 0)
        }
    }

    /// What a character makes of a bonus.
    pub fn doubled(&self, f: usize, attack: i64, health: i64) -> (i64, i64) {
        self.card(f).doubled(attack, health)
    }

    /// Soltak Ancient protects those behind it, unless they attack.
    pub fn shielded(&self, f: usize, attacker: usize) -> bool {
        !self.front(f)
            && f != attacker
            && self
                .side(f)
                .alive(in_front(self.all[f].slot))
                .iter()
                .any(|&guard| self.name(guard) == Name::SoltakAncient)
    }

    // The start of a fight

    pub fn goes_first(&self, side: usize) -> bool {
        let side = &self.sides[side];
        let quick = |&card: &usize| {
            matches!(
                self.cards.all[card].name,
                Name::HermesSandals | Name::HermesBeans
            )
        };
        side.hero == Name::SadDracula
            || side.treasures.iter().any(|(card, _)| quick(card))
            || side.spells.iter().any(quick)
    }

    /// Characters and treasures, then spells, then those who attack at once.
    pub fn start(&mut self, sides: [usize; 2]) {
        for side in sides {
            let mut waiting: Vec<Source> = self
                .alive(side)
                .into_iter()
                .filter(|&f| starts(self.name(f)))
                .map(Source::Fighter)
                .collect();
            for &(treasure, times) in &self.sides[side].treasures {
                let name = self.cards.all[treasure].name;
                if starts_treasure(name) {
                    waiting.push(Source::Treasure(name, times));
                }
            }
            while !waiting.is_empty() {
                let chosen = waiting[self.luck.pick(waiting.len())];
                // Of two equal treasures the first one goes, as in Python.
                let at = waiting.iter().position(|&source| source == chosen);
                match waiting.remove(at.unwrap()) {
                    Source::Treasure(name, times) => {
                        for _ in 0..times {
                            self.start_treasure(name, side);
                            self.settle(&[], None);
                        }
                    }
                    Source::Fighter(f) if !self.all[f].dead => self.start_fighter(f),
                    Source::Fighter(_) => {}
                }
            }
        }
        for side in sides {
            for at in 0..self.sides[side].spells.len() {
                let spell = &self.cards.all[self.sides[side].spells[at]];
                if !starts_spell(spell.name) {
                    continue;
                }
                let owner = &self.sides[side];
                let rods = if spell.cost <= 2 {
                    owner.count(Name::ForkingRod)
                } else {
                    0
                };
                for _ in 0..1 + owner.count(Name::WandOfWeirding) + rods {
                    self.start_spell(spell.name, side);
                    self.settle(&[], None);
                }
            }
        }
        for side in sides {
            for f in self.alive(side) {
                if self.name(f) == Name::LightningDragon && !self.all[f].dead {
                    self.attack(f);
                }
            }
        }
    }

    fn hit_all(&mut self, targets: &[usize], amount: i64) {
        let mut hurt = Group::default();
        for &f in targets {
            if self.damage(f, amount, NOBODY) {
                hurt.push(f);
            }
        }
        for f in hurt {
            if self.all[f].health > 0 && self.name(f) != Name::TrojanDonkey {
                self.survived(f);
            }
        }
        self.settle(&[], None);
        for f in hurt {
            // These find the places of the dead free.
            if self.name(f) == Name::TrojanDonkey && !self.all[f].dead {
                self.survived(f);
            }
        }
    }

    fn meteors(&mut self) {
        let mut everyone = self.alive(0);
        for f in self.alive(1) {
            everyone.push(f);
        }
        self.hit_all(&everyone, 1);
    }

    fn start_treasure(&mut self, name: Name, side: usize) {
        let board = self.alive(side);
        match name {
            Name::RingOfMeteors => self.meteors(),
            Name::UglyGoslingHelm => {
                if let Some(lowest) = board.iter().map(|&f| self.all[f].attack).min() {
                    let options = board.filter(|f| self.all[f].attack == lowest);
                    let chosen = self.pick(&options);
                    self.give(chosen, 10, 10, false);
                }
            }
            Name::IvoryOwl => {
                for f in board {
                    self.give(f, 2, 2, true);
                }
            }
            Name::RoundTable => {
                // All are set before the first is given, as Echowood grows with each.
                let lacks = |&f: &usize| {
                    let (attack, health) = (self.all[f].attack, self.all[f].health);
                    let most = attack.max(health);
                    (f, most - attack, most - health)
                };
                let lacking: Vec<_> = board.iter().map(lacks).collect();
                for (f, attack, health) in lacking {
                    self.give(f, attack, health, false);
                }
            }
            Name::JumpingBeans if !board.is_empty() => {
                let chosen = self.pick(&board);
                self.give(chosen, 4, 4, false);
            }
            _ => {}
        }
    }

    fn start_spell(&mut self, name: Name, side: usize) {
        let enemies = 1 - side;
        let foes = self.alive(enemies);
        match name {
            Name::FallingStars => self.meteors(),
            Name::Earthquake => {
                let front = self.sides[enemies].alive(FRONT);
                self.hit_all(&front, 2);
            }
            Name::LightningBolt | Name::Smite => {
                let (slots, amount) = if name == Name::Smite {
                    (EVERYWHERE, 30)
                } else {
                    (BACK, 10)
                };
                let options = self.sides[enemies].alive(slots);
                if !options.is_empty() {
                    let target = self.pick(&options);
                    self.hit_all(&[target], amount);
                }
            }
            Name::Fireball => {
                let options = self.sides[enemies].alive(FRONT);
                if !options.is_empty() {
                    let mut targets = Group::default();
                    let target = self.pick(&options);
                    targets.push(target);
                    for other in self.sides[enemies].alive(behind(self.all[target].slot)) {
                        targets.push(other);
                    }
                    self.hit_all(&targets, 3);
                }
            }
            Name::Shrivel if !foes.is_empty() => {
                let target = self.pick(&foes);
                let target = &mut self.all[target];
                target.attack = (target.attack - 12).max(0);
                target.health -= 12;
                target.full -= 12;
            }
            Name::PoisonApple if !foes.is_empty() => {
                let target = self.pick(&foes);
                self.all[target].health = 1;
                self.all[target].full = 1;
            }
            Name::Fog => {
                let options = foes.filter(|f| self.has(f, keyword::RANGED));
                if !options.is_empty() {
                    let target = self.pick(&options);
                    self.all[target].attack = 1;
                }
            }
            Name::Pigomorph if !foes.is_empty() => {
                let target = self.pick(&foes);
                let pig = self.cards.plain(Name::Pig, |_| true);
                self.transform(target, pig, None, (0, 0));
            }
            Name::ToilAndTrouble => {
                let mut options = self.alive(side);
                for _ in 0..options.len().min(2) {
                    let target = self.pick(&options);
                    options = options.filter(|f| f != target);
                    self.give(target, 2, 2, true);
                }
            }
            _ => {}
        }
    }

    fn start_fighter(&mut self, f: usize) {
        let copies = self.copies(f);
        match self.name(f) {
            Name::KingArthur => {
                for other in self.friends(f) {
                    if self.card(other).golden && self.is_a(other, tribe::ROYAL) {
                        self.give(other, 2 * copies, 2 * copies, true);
                    }
                }
            }
            Name::HeartwoodGuardian => {
                let amount = 2 * copies * (1 + self.count(f, Name::EvilEye));
                for other in self.supported(f) {
                    if self.is_a(other, tribe::TREANT) {
                        self.give(other, amount, amount, true);
                    }
                }
            }
            Name::RobinWood => {
                let foes = self.alive(self.enemies(f));
                if let Some(most) = foes.iter().map(|&e| self.all[e].attack).max() {
                    let options = foes.filter(|e| self.all[e].attack == most);
                    let strongest = self.pick(&options);
                    let attack = &mut self.all[strongest].attack;
                    *attack = (*attack - 7 * copies).max(0);
                }
                let friends = self.friends(f);
                let least = friends.iter().map(|&a| self.all[a].attack).min();
                let options = friends.filter(|a| Some(self.all[a].attack) == least);
                let weakest = self.pick(&options);
                self.give(weakest, 7 * copies, 0, false);
            }
            Name::AshwoodElm => {
                let amount = self.all[f].health * copies;
                for other in self.friends(f) {
                    if self.is_a(other, tribe::TREANT) {
                        self.give(other, amount, 0, false);
                    }
                }
            }
            Name::Lordy => {
                let dwarves = self
                    .friends(f)
                    .filter(|other| self.is_a(other, tribe::DWARF));
                let amount = 2 * copies * dwarves.len() as i64;
                for other in dwarves {
                    self.give(other, amount, amount, false);
                }
            }
            _ => {}
        }
    }

    // Attacking

    /// Those in front of a character in the back row.
    fn supported(&self, f: usize) -> Group {
        if self.front(f) {
            return Group::default();
        }
        let horn = self.count(f, Name::HornOfOlympus) > 0;
        self.side(f).alive(if horn {
            FRONT
        } else {
            in_front(self.all[f].slot)
        })
    }

    fn those_behind(&self, f: usize) -> Group {
        self.side(f).alive(behind(self.all[f].slot))
    }

    /// Characters by this name whose Support reaches this one.
    fn helpers(&self, f: usize, name: Name) -> Group {
        let mut slots = behind(self.all[f].slot); // the one in front may have just died
        if !slots.is_empty() && self.count(f, Name::HornOfOlympus) > 0 {
            slots = BACK;
        }
        self.side(f)
            .alive(slots)
            .filter(|other| self.name(other) == name)
    }

    /// Whether a character has a Slay ability, its own or one it was given.
    fn slays(&self, f: usize) -> bool {
        (self.has(f, keyword::SLAY) && self.name(f) != Name::BravePrincess)
            || !self.helpers(f, Name::RiverwishMermaid).is_empty()
            || (self.all[f].slot < SLOTS
                && self.is_a(f, tribe::ROYAL)
                && self.count(f, Name::CursedThrone) > 0)
            || (self.all[f].slot == 0 && self.is_hero(f, Name::SadDracula))
    }

    /// What happens between choosing a target and hitting it. Returns the target.
    pub fn before_attack(&mut self, f: usize, mut target: usize) -> usize {
        if self.name(f) == Name::WhiteStag {
            for other in self.those_behind(f) {
                let amount = 3 * self.copies(f);
                self.give(other, amount, amount, false);
            }
        }
        if self.is_a(f, tribe::MONSTER) {
            for other in self.friends(f) {
                if self.name(other) == Name::OniTyrant {
                    let amount = 13 * self.copies(other);
                    self.give(f, amount, amount, false);
                }
            }
        }
        let spears = self.count(f, Name::SpearOfAchilles);
        if spears > 0 {
            self.give(f, 7 * spears, 7 * spears, false);
        }
        if self.name(f) == Name::Medusa && self.name(target) != Name::Statue {
            let health = if self.card(f).golden { 3 } else { 6 };
            let statue = self.cards.plain(Name::Statue, |card| card.health == health);
            target = self.transform(target, statue, None, (0, 0));
        }
        if self.name(target) == Name::RottenAppletree {
            self.all[f].health = 1;
            self.all[f].full = 1;
        }
        target
    }

    pub fn after_attack(&mut self, f: usize) {
        if self.name(f) == Name::Copycat {
            for other in self.those_behind(f) {
                for _ in 0..self.copies(f) {
                    self.last_breath(other);
                }
            }
            self.settle(&[], None);
        }
    }

    /// The attacker killed its target.
    pub fn slew(&mut self, f: usize, victim: usize) {
        let mut effects = Vec::new();
        if self.name(f) == Name::BravePrincess {
            self.progress(f, 1);
        }
        if self.has(f, keyword::SLAY) {
            effects.push(Slay::Own);
        }
        for other in self.helpers(f, Name::RiverwishMermaid) {
            effects.push(Slay::Grow(self.copies(other), self.copies(other)));
        }
        let thrones = self.count(f, Name::CursedThrone);
        if thrones > 0 && self.is_a(f, tribe::ROYAL) {
            effects.push(Slay::Grow(thrones, thrones));
        }
        if self.is_hero(f, Name::SadDracula) && self.all[f].slot == 0 {
            effects.push(Slay::Grow(2, 0));
        }
        if self.is_hero(f, Name::TrophyHunter) && breathes(self.name(f)) {
            effects.push(Slay::LastBreath);
        }
        let eye = 1 + self.count(f, Name::EvilEye);
        let babas = self.helpers(f, Name::BabaYaga);
        let repeats = 1 + eye * babas.iter().map(|&baba| self.copies(baba)).sum::<i64>();
        for effect in effects {
            for _ in 0..repeats {
                match effect {
                    Slay::Own => self.slay(f, victim),
                    Slay::Grow(attack, health) => self.give(f, attack, health, true),
                    Slay::LastBreath => self.last_breath(f),
                }
                self.slay_triggered(f);
            }
        }
        self.settle(&[], None);
    }

    fn slay_triggered(&mut self, f: usize) {
        for other in self.friends(f) {
            let copies = self.copies(other);
            if self.name(other) == Name::ShadowAssassin {
                self.give(other, copies, 0, true);
            }
            if self.name(other) == Name::Jormungand && other != f {
                self.give(other, 20 * copies, 20 * copies, false);
            }
        }
        let side = self.all[f].side;
        self.sides[side].spoils.gold += self.sides[side].count(Name::BountyBoard);
        let moons = self.count(f, Name::BadMoon);
        if moons > 0 {
            self.give(f, moons, 2 * moons, true);
        }
    }

    /// A character's own Slay.
    fn slay(&mut self, f: usize, victim: usize) {
        let (side, copies) = (self.all[f].side, self.copies(f));
        match self.name(f) {
            Name::VainPire => self.give(f, copies, copies, true),
            Name::Lancelot => self.give(f, 2 * copies, 2 * copies, true),
            Name::Jormungand => self.give(f, 20 * copies, 20 * copies, false),
            Name::Chupacabra => {
                self.sides[side].spoils.monsters += copies;
                for other in self.everywhere(side, Some(f)) {
                    if self.is_a(other, tribe::MONSTER) {
                        self.give(other, copies, 0, true);
                    }
                }
            }
            Name::Polywoggle => self.polywoggle(f),
            Name::SouthernSiren => {
                for _ in 0..copies {
                    let (card, slot) = (self.all[victim].card, self.all[f].slot);
                    self.summon(side, card, slot, Some(self.remains(victim)));
                }
            }
            Name::OgrePrincess => {
                let golden = self.card(f).golden;
                self.sides[side].spoils.recruits.push(golden);
            }
            Name::KittyCutpurse => self.sides[side].spoils.gold += copies,
            Name::FeastingDragon => self.sides[side].spoils.offers += copies,
            Name::Aon => self.sides[side].spoils.discount += copies,
            _ => {}
        }
    }

    /// Also the dead that we started with, who will be back.
    fn everywhere(&self, side: usize, more: Option<usize>) -> Vec<usize> {
        let mut found: Vec<usize> = self.alive(side).to_vec();
        for f in more
            .into_iter()
            .chain(self.sides[side].fighters.iter().copied())
        {
            if !found.contains(&f) {
                found.push(f);
            }
        }
        found
    }

    // Quests, and what else only shows after the fight

    fn progress(&mut self, f: usize, amount: i64) {
        let quest = &mut self.all[f].quest;
        if *quest != 0 {
            *quest = (*quest - amount).max(0);
        }
    }

    pub fn dealt(&mut self, f: usize, amount: i64) {
        if self.name(f) == Name::Hercules {
            self.progress(f, amount);
        }
    }

    pub fn grown(&mut self, f: usize) {
        let fighter = &self.all[f];
        if self.name(f) == Name::Lancelot && fighter.attack.max(fighter.health) >= 25 {
            self.progress(f, 1);
        }
    }

    /// Echowood gains what another one of its side does, but not what it loses. What it
    /// gains this way does not count for a second Echowood.
    pub fn echo(&mut self, f: usize, attack: i64, health: i64) {
        let (attack, health) = (attack.max(0), health.max(0));
        if attack == 0 && health == 0 {
            return;
        }
        for other in self.friends(f) {
            if other != f && self.name(other) == Name::Echowood {
                let copies = self.copies(other);
                let fighter = &mut self.all[other];
                fighter.attack += attack * copies;
                fighter.health += health * copies;
                fighter.full += health * copies;
            }
        }
    }

    fn first_dead(&mut self, f: usize) {
        let (side, root) = (self.all[f].side, self.all[f].root);
        if self.sides[side].spoils.first_dead.is_none() {
            // Not the Statue it may be by now.
            self.sides[side].spoils.first_dead = Some(root);
            let coins = 4 * self.count(f, Name::CoinOfCharon);
            let charon = self.is_hero(f, Name::Charon) as i64;
            self.give(f, coins + 2 * charon, coins + charon, true);
        }
        let manuals = self.count(f, Name::MonsterManual);
        if manuals > 0 && self.is_a(f, tribe::MONSTER) {
            self.give(f, 2 * manuals, 0, true);
        }
        if self.name(f) == Name::HumptyDumpty {
            self.all[root].broken = true;
        }
    }

    fn polywoggle(&mut self, f: usize) {
        let level = (self.side(f).level + 1).min(6);
        let options = self.pool(self.card(f).golden, |card| card.level == level);
        let root = self.all[f].root;
        if self.all[f].dead {
            self.all[root].reborn = true;
        } else if !options.is_empty() {
            // What it had gained stays.
            let new = self.pick(&options);
            let (old, into, fighter) = (self.card(f), &self.cards.all[new], &self.all[f]);
            let stats = (
                into.attack + fighter.attack - old.attack,
                into.health + fighter.full - old.health,
            );
            self.transform(f, new, Some(stats), self.all[f].bonus);
            self.all[root].became = Some(new);
        }
    }

    // Damage and death

    pub fn survived(&mut self, f: usize) {
        for other in self.friends(f) {
            if self.name(other) == Name::DarkwoodCreeper {
                self.give(f, self.copies(other), 0, true);
            }
        }
        let (side, copies) = (self.all[f].side, self.copies(f));
        match self.name(f) {
            Name::Greedy => self.sides[side].spoils.gold += copies,
            Name::Nutcracker => self.progress(f, 1),
            Name::Angry => {
                for other in self.friends(f) {
                    if self.is_a(other, tribe::DWARF) {
                        self.give(other, 2 * copies, 2 * copies, false);
                    }
                }
            }
            Name::TrojanDonkey => {
                let (level, golden) = (self.sides[side].level, self.card(f).golden);
                let options = self.pool(false, |card| match golden {
                    true => card.level == level,
                    false => card.level <= level,
                });
                self.summon_some(f, &options, None);
            }
            _ => {}
        }
    }

    /// One of these characters, if there are any and there is room.
    fn summon_some(&mut self, f: usize, options: &[usize], more: Option<(i64, i64)>) {
        let (side, slot) = (self.all[f].side, self.all[f].slot);
        if !options.is_empty() && !self.sides[side].full() {
            let new = self.pick(options);
            let card = &self.cards.all[new];
            let stats = more.map(|(attack, health)| (card.attack + attack, card.health + health));
            self.summon(side, new, slot, stats);
        }
    }

    pub fn died(&mut self, f: usize) {
        let (side, slot) = (self.all[f].side, self.all[f].slot);
        self.first_dead(f);
        self.last_breath(f);
        for other in self.alive(side) {
            let copies = self.copies(other);
            match self.name(other) {
                Name::WaterWraith if self.adjacent(other, f) => {
                    self.give(other, copies, copies, true)
                }
                Name::BeardedVulture if self.is_a(f, tribe::ANIMAL) => {
                    self.give(other, 3 * copies, 3 * copies, false)
                }
                Name::QueenOfHearts if self.is_a(f, tribe::EVIL) => {
                    self.give(other, 2 * copies, 2 * copies, false)
                }
                _ => {}
            }
        }
        let rings = self.sides[side].count(Name::RingOfThunder);
        if rings > 0 {
            for other in self.those_behind(f) {
                self.give(other, rings, rings, false);
            }
        }
        let sabers = self.sides[1 - side].count(Name::DraculasSaber);
        if sabers > 0 {
            for other in self.alive(1 - side) {
                self.give(other, sabers, sabers, false);
            }
        }
        if self.is_a(f, tribe::EVIL) {
            for _ in 0..self.sides[side].count(Name::AncientSarcophagus) {
                self.strike(1 - side, 3);
            }
        }
        if self.sides[side].hero == Name::Mordred && !self.sides[side].used.mordred {
            // Who comes stays in the hand too.
            if let Some(first) = self.sides[side].hand.first().cloned() {
                self.sides[side].used.mordred = true;
                self.summon(side, first.card, slot, Some((first.attack, first.health)));
            }
        }
        let flying =
            |card: &crate::fight::InHand| self.cards.all[card.card].name == Name::TimeFlies;
        if let Some(at) = self.sides[side].hand.iter().position(flying) {
            if !self.sides[side].full() {
                let new = self.sides[side].hand.remove(at);
                self.summon(side, new.card, slot, Some((new.attack, new.health)));
            }
        }
        if self.sides[side].count(Name::PhoenixFeather) > 0 && !self.sides[side].used.phoenix {
            let most = self
                .alive(side)
                .iter()
                .map(|&other| self.all[other].attack)
                .max();
            if self.all[f].attack >= most.unwrap_or(0) {
                self.sides[side].used.phoenix = true;
                self.summon(side, self.all[f].card, slot, Some(self.remains(f)));
            }
        }
        let mirrors = self.sides[side].count(Name::MirrorMirror);
        if mirrors > 0 && self.all[f].starter && self.front(f) {
            let plain = self.cards.plain_version(self.all[f].card);
            self.summon(side, plain, slot, Some((1, 1)));
        }
    }

    /// Damage to anyone on this side who is not dying yet.
    fn strike(&mut self, side: usize, amount: i64) {
        let options = self.alive(side).filter(|e| self.all[e].health > 0);
        if !options.is_empty() {
            let target = self.pick(&options);
            if self.damage(target, amount, NOBODY) && self.all[target].health > 0 {
                self.survived(target);
            }
        }
    }

    /// One of ours was attacked and killed.
    pub fn avenge(&mut self, f: usize) {
        if self.is_a(f, tribe::ROYAL) {
            for other in self.friends(f) {
                if self.name(other) == Name::CourtWizard && !self.all[other].dead {
                    self.attack(other);
                }
            }
        }
    }

    fn adjacent(&self, a: usize, b: usize) -> bool {
        self.all[a].slot.abs_diff(self.all[b].slot) == 1 && self.front(a) == self.front(b)
    }

    pub fn summoned(&mut self, f: usize) {
        let side = self.all[f].side;
        if self.is_hero(f, Name::Geppetto) {
            let level = self.sides[side].level;
            self.give(f, level, level, false);
        }
        let portals = self.count(f, Name::SummoningPortal);
        if portals > 0 {
            let amount = 2 * portals * self.sides[side].summoned;
            self.give(f, amount, amount, false);
        }
        for other in self.alive(side) {
            if self.name(other) == Name::Hippocampus && self.is_a(f, tribe::ANIMAL) {
                self.give(other, 0, 2 * self.copies(other), true);
            }
        }
        let copies = self.count(f, Name::Reduplicator);
        if copies > 0 && !self.sides[side].used.reduplicator {
            self.sides[side].used.reduplicator = true;
            for _ in 0..copies {
                let new = &self.all[f];
                let stats = (new.attack - new.bonus.0, new.health - new.bonus.1);
                self.summon(side, new.card, new.slot, Some(stats));
            }
        }
    }

    fn last_breath(&mut self, f: usize) {
        if !breathes(self.name(f)) {
            return;
        }
        self.breathe(f);
        let side = self.all[f].side;
        if self.is_hero(f, Name::Muerte) && !self.sides[side].used.muerte {
            self.sides[side].used.muerte = true;
            self.breathe(f);
        }
    }

    /// Some of a kind, with more attack if the one who died was golden.
    fn summon_named(&mut self, f: usize, name: Name, attack: i64, count: usize) {
        for _ in 0..count {
            let card = self.cards.plain(name, |card| card.attack == attack);
            self.summon(self.all[f].side, card, self.all[f].slot, None);
        }
    }

    fn breathe(&mut self, f: usize) {
        let (side, slot, copies) = (self.all[f].side, self.all[f].slot, self.copies(f));
        let strength = |fight: &Self| (fight.all[f].attack * copies, fight.all[f].full * copies);
        match self.name(f) {
            Name::BlackCat => self.summon_named(f, Name::Cat, copies, 1),
            Name::PrincessPeep => self.summon_named(f, Name::Sheep, copies, 3),
            Name::ThreeBigPigs => self.summon_named(f, Name::BigPig, 3 * copies, 3),
            Name::BabyBear => self.summon_named(f, Name::PapaBear, 4 * copies, 1),
            Name::PapaBear => self.summon_named(f, Name::MamaBear, 6 * self.card(f).attack / 4, 1),
            Name::Romeo => {
                let dead = &self.sides[side].dead;
                let juliet = dead.iter().copied().find(|&d| self.name(d) == Name::Juliet);
                if let Some(juliet) = juliet {
                    let old = &self.all[juliet];
                    let stats = (old.attack, old.full);
                    if let Some(new) = self.summon(side, old.card, slot, Some(stats)) {
                        self.sides[side].dead.retain(|&d| d != juliet);
                        self.give(new, 7 * copies, 7 * copies, true);
                    }
                }
            }
            Name::FriendlySpirit => {
                let options = self.alive(side);
                if !options.is_empty() {
                    let target = self.pick(&options);
                    let (attack, health) = strength(self);
                    self.give(target, attack, health, false);
                }
            }
            Name::GoodBoy => {
                for other in self.alive(side) {
                    if other != f && self.is_a(other, tribe::GOOD) {
                        let (attack, health) = strength(self);
                        self.give(other, attack, health, false);
                    }
                }
            }
            Name::EmpressPea => {
                for other in self.those_behind(f) {
                    if self.has(other, keyword::SUPPORT) {
                        let (attack, health) = strength(self);
                        self.give(other, attack, health, false);
                    }
                }
            }
            Name::WretchedMummy => self.strike(1 - side, strength(self).0),
            Name::PuffPuff | Name::BabyPuff => {
                self.sides[side].spoils.puffs += copies;
                for other in self.everywhere(side, None) {
                    if self.card(other).puff {
                        self.give(other, copies, copies, true);
                    }
                }
            }
            Name::GreatPumpkin => {
                let mut evil = self.sides[side].dead.clone();
                evil.retain(|&dead| self.is_a(dead, tribe::EVIL));
                for dead in evil {
                    let level = self.card(dead).level;
                    let options = self.pool(self.card(f).golden, |card| {
                        card.tribes & tribe::EVIL != 0 && card.level < level
                    });
                    self.summon_some(f, &options, None);
                }
            }
            Name::Wombats => {
                let level = self.sides[side].level;
                let options = self.pool(self.card(f).golden, |card| card.level <= level);
                let more = strength(self);
                self.summon_some(f, &options, Some(more));
            }
            Name::TweedleDee => {
                let (attack, health) = strength(self);
                let dum = self.cards.plain(Name::TweedleDum, |_| true);
                self.summon(side, dum, slot, Some((health, attack)));
            }
            Name::PrizedPig => self.sides[1 - side].spoils.gold += copies,
            Name::Lucky => self.sides[side].spoils.lucky += copies,
            _ => {}
        }
    }

    /// Characters that chance can bring, golden or not.
    fn pool(&self, golden: bool, wanted: impl Fn(&Card) -> bool) -> Vec<usize> {
        let pool = &self.cards.pool[golden as usize];
        pool.iter()
            .copied()
            .filter(|&card| wanted(&self.cards.all[card]))
            .collect()
    }
}
