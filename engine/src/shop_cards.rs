//! What cards do in the shop: a port of brawlin/shop_cards.py, in the same order.

use crate::cards::{tribe, Card, Kind, Name};
use crate::fight::SLOTS;
use crate::fight::{Fight, Outcome};
use crate::shop::{sum, Gift, Id, Shop, Zone, MAX_LEVEL, NO_CARD};

const SHOP_SLOTS: usize = 7;
const GIFT_SLOT: usize = 6;
/// The Fates: a copy of the first character we buy comes with every round, until we have
/// the upgraded one. It is kept among the gifts, with this level, and stays there without a
/// card once that is done.
const DESTINED: i64 = -1;

/// At whom a spell is aimed: any of these tribes.
fn aimed(name: Name) -> Option<u32> {
    use Name::*;
    Some(match name {
        SugarAndSpice | ShardOfTheIceQueen | EvilTwin => tribe::GOOD,
        WitchsBrew | BeautysInfluence => tribe::EVIL,
        ExpoNaturalGrowth => tribe::TREANT,
        JekyllsConcoction => tribe::MONSTER,
        QueensGrace => tribe::ROYAL,
        MagicResearch | LunasGrace | Mixawizzle | PotionOfHeroism | TrueLovesKiss
        | BlazeOfGlory | BurningPalm | FeedTheKraken | Stoneskin | TheEnd | WizardsTest
        | CrocBait | Fierceify | Gigantify | Knighthood => ANYONE,
        _ => return None,
    })
}

const ANYONE: u32 = 0;

fn puff(card: &Card) -> bool {
    matches!(card.name, Name::PuffPuff | Name::BabyPuff)
}

impl Shop<'_> {
    pub fn give(&mut self, id: Id, attack: i64, health: i64, lasting: bool) {
        let bonus = self.card(id).doubled(attack, health);
        let item = self.item_mut(id);
        if lasting {
            (item.attack, item.health) = sum((item.attack, item.health), bonus);
        } else {
            item.brawl = sum(item.brawl, bonus);
        }
    }

    // Bonuses that others on the table give

    pub fn bonus(&self, still: &Fight, who: usize) -> (i64, i64) {
        let (attack, health) = still.bonus(who);
        let card = still.card(who);
        let more = match card.name {
            Name::GingerbreadKnight if self.health <= 20 => 7 * card.copies(),
            Name::ScionOfTheStorm => 2 * card.copies() * self.run.spells_cast,
            _ => 0,
        };
        (attack + more, health + more)
    }

    /// Shoulder Faeries have the attack of the strongest Evil character on the board and
    /// the health of the healthiest Good one.
    pub fn copy_best(&self, shown: &mut Vec<(i64, i64)>) {
        let copies = |item| self.known(item).name == Name::ShoulderFaeries;
        if !self.items.iter().any(copies) {
            return;
        }
        let board = self.in_zone(Zone::Character);
        let others: Vec<usize> = (0..self.items.len())
            .filter(|&at| {
                let item = &self.items[at];
                board.contains(&item.id)
                    && self.known(item).kind == Kind::Character
                    && !copies(item)
            })
            .collect();
        let of = |tribe| {
            others
                .iter()
                .filter(move |&&at| self.is_a(self.items[at].id, tribe))
        };
        let attack = of(tribe::EVIL).map(|&at| shown[at].0).max();
        let health = of(tribe::GOOD).map(|&at| shown[at].1).max();
        for (at, item) in self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| copies(item))
        {
            let card = self.known(item);
            if let Some(attack) = attack {
                shown[at].0 += attack * card.copies() - card.attack;
            }
            if let Some(health) = health {
                shown[at].1 += health * card.copies() - card.health;
            }
        }
    }

    // The shop itself

    /// Which slots the shop fills with characters.
    fn character_slots(&self) -> std::ops::Range<usize> {
        let count = match self.round {
            7.. => 5,
            3.. => 4,
            _ => 3,
        };
        if self.is_hero(Name::PiedPiper) {
            let end = if self.round < 3 { 5 } else { 6 };
            return end - (count + 1)..end;
        }
        5 - count..5
    }

    pub fn first_slot(&self) -> usize {
        self.character_slots().start
    }

    /// Which slots the shop fills, and with what.
    pub fn slots(&self) -> Vec<(usize, Kind)> {
        let characters = self.character_slots();
        let end = characters.end;
        let mut found: Vec<_> = characters.map(|slot| (slot, Kind::Character)).collect();
        if self.times(Name::FoolsGold) > 0 || self.is_hero(Name::Loki) {
            return found;
        }
        let mut spells = 1 + self.times(Name::BigBookOfSpells) as usize;
        spells += self.is_hero(Name::PotionMaster) as usize;
        spells += (self.is_hero(Name::Sphinx) && self.health <= 20) as usize;
        found.extend((end..(end + spells).min(SHOP_SLOTS)).map(|slot| (slot, Kind::Spell)));
        found
    }

    pub fn level_up(&mut self) {
        if self.is_hero(Name::PeterPants) {
            self.run.offer_bonus = sum(self.run.offer_bonus, (1, 1));
            return;
        }
        self.level += 1;
        if self.is_hero(Name::Goldilocks) {
            self.gold += 2;
            self.run.one_level = true;
        } else if self.is_hero(Name::PhoenixAngel) {
            self.good_gift();
        } else if self.is_hero(Name::Mask) && self.level == 3 {
            for _ in 0..2 {
                self.receive(self.cards.bare(Name::AllADream));
            }
        } else if self.is_hero(Name::Grandmother) && self.level == MAX_LEVEL {
            self.hero = Some(self.cards.bare(Name::BigBadWolf));
        } else if self.is_hero(Name::Apocalypse) && self.level == MAX_LEVEL {
            self.apocalypse();
        }
    }

    /// The board and the hand are gone, and strangers take the board, all different.
    fn apocalypse(&mut self) {
        let ours = |zone| matches!(zone, Zone::Character | Zone::Hand);
        self.items.retain(|item| !ours(item.zone));
        let mut options = self.of_level(Kind::Character, self.level);
        for slot in 0..SLOTS {
            let card = self.pick(&options);
            let id = self.add(card, Zone::Character, slot);
            self.item_mut(id).new = true;
            options.retain(|&other| other != card);
        }
    }

    /// The player rolled, or Free Roll did.
    pub fn rolled(&mut self) {
        let offers = self.offers();
        if self.is_hero(Name::MadCatter) && !offers.is_empty() {
            let chosen = self.pick_item(&offers);
            self.give(chosen, self.level, self.level, true);
        }
    }

    fn good_gift(&mut self) {
        let mut options = self.of_level(Kind::Character, self.level);
        options.retain(|&card| self.cards.all[card].tribes & tribe::GOOD != 0);
        let chosen = self.pick(&options);
        self.receive(chosen);
    }

    pub fn lowest_level(&self) -> i64 {
        let shadow = self.is_hero(Name::PansShadow) && self.level >= 4;
        if shadow || self.times(Name::OldToad) > 0 {
            4
        } else {
            2
        }
    }

    /// What a character has gained when it turns up in the shop.
    pub fn fresh(&self, card: usize, slot: usize) -> (i64, i64) {
        let card = &self.cards.all[card];
        if card.kind != Kind::Character {
            return (0, 0);
        }
        let mut bonus = self.run.offer_bonus;
        let mut extra = self.times(Name::FairyTail) + 10 * self.times(Name::EmbiggeningStone);
        let tribes = card.tribes | self.everyone();
        if tribes & tribe::MONSTER != 0 {
            bonus.0 += self.run.monster_attack;
        }
        if puff(card) {
            bonus = sum(bonus, self.run.puffs);
        }
        if self.is_hero(Name::PiedPiper) && slot == self.first_slot() {
            extra += 1;
        }
        if tribes & tribe::DWARF != 0 {
            let ours = self.items.iter().filter(|item| self.is_ours(item));
            let wights = ours
                .map(|i| self.known(i))
                .filter(|c| c.name == Name::PrincessWight);
            extra += wights.map(Card::copies).sum::<i64>();
        }
        sum(bonus, (extra, extra))
    }

    pub fn discount(&self, item: &crate::shop::Item) -> i64 {
        if item.zone != Zone::Shop {
            return 0;
        }
        let card = self.known(item);
        match card.kind {
            Kind::Spell => {
                if self.is_hero(Name::Sphinx) && self.run.free_spells.contains(&card.same) {
                    return card.cost;
                }
                2 * self.times(Name::MerlinsHat)
                    + self.times(Name::MoonsongHorn)
                    + self.run.spell_discount
            }
            Kind::Character if self.is_hero(Name::Xelhua) => (card.cost - 3).max(0),
            _ => 0,
        }
    }

    // The round

    pub fn begin(&mut self) {
        if self.is_hero(Name::Skip) {
            self.round = 1;
            self.gain_xp(2);
        } else if self.is_hero(Name::PeterPants) {
            self.level = 3;
        }
        self.became();
    }

    /// A hero was picked.
    pub fn became(&mut self) {
        let hero = self
            .hero
            .map_or(Name::Other, |hero| self.cards.all[hero].name);
        let (brings, count) = match hero {
            Name::Gwen => (Name::Knighthood, 1),
            Name::Rumplestiltskin => (Name::SpinningGold, 1),
            Name::HeadlessHorseman => (Name::Kidnap, 3),
            Name::Puffy => (Name::BabyPuff, 1),
            _ => (Name::Other, 0),
        };
        for _ in 0..count {
            self.receive(self.cards.bare(brings));
        }
        if hero == Name::PhoenixAngel && self.round != 0 {
            self.good_gift();
        }
        if hero == Name::Goldilocks && self.round != 0 {
            self.gold += 2;
            self.run.one_level = true;
        }
    }

    pub fn extra_income(&self) -> i64 {
        self.times(Name::SpinningWheel)
            + 4 * self.times(Name::FoolsGold)
            + self.is_hero(Name::CursedKing) as i64
            + self.is_hero(Name::Sharebear) as i64
    }

    /// What the last fight changes, for our cards and for the next round.
    pub fn fought(&mut self, fight: &Fight, side: usize, outcome: Outcome) {
        let (won, lost) = (
            outcome.winner == Some(side),
            outcome.winner.is_some_and(|winner| winner != side),
        );
        if lost {
            self.health -= outcome.damage;
        }
        let (ours, foe) = (&fight.sides[side], &fight.sides[1 - side]);
        let spoils = &ours.spoils;
        let cast = |name| {
            let spells = ours.spells.iter();
            spells
                .filter(|&&spell| self.cards.all[spell].name == name)
                .count()
        };
        let (wagers, wishes, glory, kidnaps) = (
            cast(Name::RecklessWager) as i64,
            cast(Name::WishUponAStar) as i64,
            cast(Name::ForGlory),
            cast(Name::Kidnap),
        );
        let mut quests = vec![];
        let board = self.in_zone(Zone::Character);
        for (&id, &f) in board.iter().zip(&ours.fighters) {
            let f = &fight.all[f];
            if f.broken {
                self.remove(id);
                continue;
            }
            if let Some(became) = f.became {
                self.transform(id, became);
            } else if f.reborn {
                let options = self.of_level(Kind::Character, (self.level + 1).min(MAX_LEVEL));
                let into = self.pick(&options);
                self.transform(id, self.like(id, into));
            }
            let item = self.item_mut(id);
            (item.attack, item.health) = sum((item.attack, item.health), f.gained);
            if won {
                (item.attack, item.health) = sum((item.attack, item.health), item.if_won);
                let eggs = self.times(Name::EasterEgg);
                if !f.dead && eggs > 0 {
                    self.give(id, eggs, eggs, true);
                }
            }
            let left = self.item(id).counter;
            if f.quest < left {
                quests.push((id, left - f.quest));
            }
        }
        for at in 0..self.items.len() {
            let (id, zone, card) = {
                let item = &self.items[at];
                (item.id, item.zone, self.known(item))
            };
            if card.kind != Kind::Character || zone == Zone::Character {
                continue;
            }
            if self.is_a(id, tribe::MONSTER) {
                self.give(id, spoils.monsters, 0, true);
            }
            if puff(card) {
                self.give(id, spoils.puffs, spoils.puffs, true);
            }
            if zone == Zone::Shop {
                self.give(id, spoils.offers, spoils.offers, true);
            }
        }
        self.run.monster_attack += spoils.monsters;
        self.run.puffs = sum(self.run.puffs, (spoils.puffs, spoils.puffs));
        self.run.offer_bonus = sum(self.run.offer_bonus, (spoils.offers, spoils.offers));
        (self.run.spell_discount, self.run.cheaper) = (spoils.discount, spoils.lucky);

        self.run.next_gold += spoils.gold + (foe.hero == Name::Sharebear) as i64;
        for f in fight.alive(side) {
            if fight.name(f) == Name::PrizedPig {
                self.run.next_gold += 2 * fight.copies(f);
            }
        }
        let saves = self.times(Name::PiggieBank);
        if saves > 0 {
            self.run.next_gold += self.gold + saves * (self.gold / 5);
        }
        if won {
            self.run.next_gold += 3 * wagers;
            self.run.next_xp += wishes;
            let gift = Gift {
                level: self.level,
                ..Gift::default()
            };
            self.run.gifts.extend(vec![gift; glory]);
        }
        self.health += self.times(Name::RingOfRegeneration) + self.is_hero(Name::Iggy) as i64;
        if self.is_hero(Name::CursedKing) && self.spells.is_empty() {
            self.health -= 3;
        }
        for &golden in &spoils.recruits {
            let level = if golden { self.level } else { 0 };
            self.run.gifts.push(Gift {
                level,
                ..Gift::default()
            });
        }
        if let Some(victim) = foe.spoils.first_dead {
            let copies = kidnaps + self.times(Name::GlovesOfThieving) as usize;
            let (card, stats) = (Some(fight.all[victim].card), Some(fight.remains(victim)));
            self.run.gifts.extend(vec![
                Gift {
                    card,
                    level: 0,
                    stats
                };
                copies
            ]);
        }
        if self.is_hero(Name::Zippee) {
            self.run.kills += foe.fallen;
            while self.run.kills >= 15 {
                self.run.kills -= 15;
                let card = Some(self.cards.bare(Name::EvilTwin));
                self.run.gifts.push(Gift {
                    card,
                    ..Gift::default()
                });
            }
        }
        for (id, amount) in quests {
            self.quest(id, amount);
        }
        let theirs: Vec<usize> = foe.treasures.iter().map(|treasure| treasure.0).collect();
        self.treasures_after(theirs, won, lost);
        self.hurt();
    }

    /// Morgan le Fay finds a treasure at 20 health and another at 5.
    pub fn hurt(&mut self) {
        if self.is_hero(Name::MorganLeFay) {
            while self.run.consoled < 2 && self.health <= [20, 5][self.run.consoled] {
                self.run.consoled += 1;
                self.find_treasure(self.level);
            }
        }
    }

    fn treasures_after(&mut self, theirs: Vec<usize>, won: bool, lost: bool) {
        let held: Vec<_> = self
            .in_zone(Zone::Treasure)
            .iter()
            .map(|&id| self.item(id).clone())
            .collect();
        for item in held {
            let name = self.known(&item).name;
            let times = self.times(name);
            match name {
                Name::HolyGrail => self.run.next_gold += 1000 * times,
                Name::SecretStash if lost => {
                    self.run.next_gold += 3 * times;
                    self.health += 3 * times;
                }
                Name::KrampusSleigh if won => {
                    self.run.next_gold += 5 * times;
                    self.choose_treasure(theirs.clone());
                }
                Name::LockedChest => {
                    if item.counter > 1 {
                        self.item_mut(item.id).counter -= 1;
                        continue;
                    }
                    self.find_treasure(3);
                }
                Name::PandorasBox => {
                    let options = self.of_level(Kind::Treasure, 7);
                    let chosen = self.pick(&options);
                    self.add(chosen, Zone::Treasure, item.slot);
                }
                Name::NeedleNoseDaggers if lost => {}
                _ => continue,
            }
            self.remove(item.id);
        }
    }

    fn receive_gift(&mut self, gift: Gift) {
        let card = gift.card.unwrap_or_else(|| {
            let options = match gift.level {
                0 => self.up_to(Kind::Character, self.level),
                level => self.of_level(Kind::Character, level),
            };
            self.pick(&options)
        });
        let id = self.receive(card).unwrap_or_else(|| {
            // No room, so it waits in the shop for free.
            if self.taken(Zone::Shop, GIFT_SLOT) {
                return NO_CARD;
            }
            let id = self.add(card, Zone::Shop, GIFT_SLOT);
            self.item_mut(id).price = Some(0);
            id
        });
        if let (true, Some(stats)) = (id != NO_CARD, gift.stats) {
            let item = self.item_mut(id);
            (item.attack, item.health) = stats;
        }
    }

    /// Change what a card in the shop costs.
    fn set_cost(&mut self, id: Id, less: i64) {
        let item = self.item(id);
        let price = (self.cost(item) - less).max(0) + self.discount(item);
        self.item_mut(id).price = Some(price);
    }

    /// The Fates: who has to be in the shop as a round starts.
    pub fn destined(&self) -> Option<usize> {
        self.fate().filter(|_| self.is_hero(Name::Fates))
    }

    fn fate(&self) -> Option<usize> {
        let fate = self.run.gifts.iter().find(|gift| gift.level == DESTINED);
        fate.and_then(|gift| gift.card)
    }

    /// Somebody was upgraded.
    pub fn fulfilled(&mut self, golden: usize) {
        if self
            .fate()
            .is_some_and(|fate| self.cards.all[fate].upgrade == Some(golden))
        {
            self.set_fate(None);
        }
    }

    fn set_fate(&mut self, card: Option<usize>) {
        for gift in &mut self.run.gifts {
            if gift.level == DESTINED {
                gift.card = card;
            }
        }
    }

    pub fn round_started(&mut self) {
        let gifts = std::mem::take(&mut self.run.gifts);
        let (stays, comes): (Vec<Gift>, _) =
            gifts.into_iter().partition(|gift| gift.level == DESTINED);
        self.run.gifts = stays;
        for gift in comes {
            self.receive_gift(gift);
        }
        for _ in 0..self.run.cheaper {
            let offers = self.offers();
            if !offers.is_empty() {
                let chosen = self.pick_item(&offers);
                self.set_cost(chosen, 2);
            }
        }
        self.run.cheaper = 0;
        if self.is_hero(Name::Loki) {
            let options = self.up_to(Kind::Spell, self.level);
            self.cast_by_chance(options);
        }
        if self.round > 1 {
            for id in self.ours() {
                let card = self.card(id);
                if card.name == Name::HappyLittleTree {
                    self.give(id, 0, 2 * card.copies(), true);
                }
            }
        }
    }

    // Upgrades and treasures

    /// How many make an upgraded one; 0 if it has none.
    pub fn copies_needed(&self, card: &Card) -> usize {
        if puff(card) || card.name == Name::TestDummy {
            return 0;
        }
        if card.name == Name::Nian || self.is_hero(Name::KingMidas) {
            return 2;
        }
        if self.times(Name::SkyCastle) > 0 && (card.tribes | self.everyone()) & tribe::ROYAL != 0 {
            return 2;
        }
        let animal = card.tribes & tribe::ANIMAL != 0;
        if self.is_hero(Name::WonderWaddle) && card.level == 2 && animal {
            return 2;
        }
        3
    }

    /// The level of the treasure an upgrade gives, or 0.
    pub fn triple_reward(&self, new: usize) -> i64 {
        let card = &self.cards.all[new];
        match card.name {
            _ if self.is_hero(Name::KingMidas) => 0,
            Name::BlindMouse => 4,
            _ => card.level,
        }
    }

    pub fn treasure_level(&self, level: i64) -> i64 {
        let better = self
            .in_zone(Zone::Treasure)
            .into_iter()
            .map(|id| match self.card(id).name {
                Name::MagicRunes => 1,
                Name::TreasureMap => 2,
                _ => 0,
            });
        level + self.is_hero(Name::HoardDragon) as i64 + better.sum::<i64>()
    }

    /// Get on with a quest. The reward is a treasure and an upgrade.
    fn quest(&mut self, id: Id, amount: i64) {
        let item = self.item_mut(id);
        if item.counter <= 0 {
            return;
        }
        item.counter = (item.counter - amount).max(0);
        if item.counter == 0 {
            let card = self.card(id);
            let level = card.level + self.times(Name::NobleSteed);
            if card.upgrade.is_some() {
                self.upgrade(id);
            }
            let name = self.card(id).same;
            if !self.run.finished_quests.contains(&name) {
                self.run.finished_quests.push(name);
            }
            self.find_treasure(level);
        }
    }

    pub fn got_treasure(&mut self, id: Id) {
        match self.card(id).name {
            Name::FancyPants => self.bought = 0, // so the next one still counts as the first
            Name::LockedChest => self.item_mut(id).counter = 3,
            _ => {}
        }
        if self.is_hero(Name::SirGalahad) {
            for each in self.ours() {
                self.give(each, 1, 1, true);
            }
        }
    }

    pub fn lost_treasure(&mut self, name: Name) {
        if name == Name::SkippingStone {
            self.gain_xp(2);
            self.health += 2;
        }
    }

    // Buying

    pub fn after_buying(&mut self, new: Id) {
        let chosen = self.run.gifts.iter().any(|gift| gift.level == DESTINED);
        if self.is_hero(Name::Fates) && !chosen {
            self.run.gifts.push(Gift {
                card: Some(self.item(new).card),
                level: DESTINED,
                stats: None,
            });
        }
        for id in self.ours() {
            let card = self.card(id);
            if id != new && card.name == Name::Hippocampus {
                if self.is_a(new, tribe::ANIMAL) {
                    self.give(id, 0, 2 * card.copies(), true);
                }
            } else if card.name == Name::PrincessWight && self.is_a(new, tribe::DWARF) {
                self.quest(id, 1);
            }
        }
        if self.is_a(new, tribe::ROYAL) && self.card(new).name != Name::LonelyPrince {
            // Those in the shop too.
            let ids: Vec<Id> = self.items.iter().map(|item| item.id).collect();
            for id in ids {
                let card = self.card(id);
                if card.name == Name::LonelyPrince {
                    self.transform(id, self.cards.character(Name::FrogPrince, card.golden));
                }
            }
            let fate = self.fate().map(|fate| self.cards.all[fate].name);
            if fate == Some(Name::LonelyPrince) {
                self.set_fate(Some(self.cards.character(Name::FrogPrince, false)));
            }
        }
        let treasures = self.in_zone(Zone::Treasure);
        let midas = treasures
            .into_iter()
            .find(|&id| self.card(id).name == Name::HandOfMidas);
        if let (Some(midas), Some(_)) = (midas, self.card(new).upgrade) {
            self.upgrade(new);
            self.remove(midas);
        }
        if self.bought == 1 {
            let times = self.times(Name::FancyPants);
            self.give(new, 3 * times, 3 * times, true);
        }
        if self.is_a(new, tribe::EVIL) {
            let times = self.times(Name::DarkContract);
            self.give(new, 5 * times, 5 * times, false);
        }
    }

    /// The new character keeps what the old one had gained.
    pub fn transform(&mut self, id: Id, into: usize) {
        let gained = self.gained(self.item(id));
        let card = &self.cards.all[into];
        let item = self.item_mut(id);
        (item.card, item.tribes, item.counter, item.new) = (into, None, 0, true);
        (item.attack, item.health) = sum((card.attack, card.health), gained);
    }

    /// This card, or its upgraded version if the character is upgraded.
    fn like(&self, id: Id, card: usize) -> usize {
        let upgraded = self.cards.all[card]
            .upgrade
            .filter(|_| self.card(id).golden);
        upgraded.unwrap_or(card)
    }

    // Spells

    /// Whom a spell can be cast on, or None if it is not aimed.
    pub fn targets(&self, spell: usize) -> Option<Vec<Id>> {
        let name = self.cards.all[spell].name;
        let wanted = aimed(name)?;
        let mut found = self.ours();
        if wanted != ANYONE {
            found.retain(|&id| self.is_a(id, wanted));
        }
        if name == Name::Knighthood {
            found.retain(|&id| self.card(id).upgrade.is_some());
        }
        Some(found)
    }

    pub fn cast(&mut self, id: Id, target: Id) {
        let (spell, price) = (self.item(id).card, self.cost(self.item(id)));
        let card = &self.cards.all[spell];
        self.gold -= price;
        self.remove(id);
        self.spell_used = !card.again;
        // Mask can become The Sphinx.
        let counts = self.is_hero(Name::Sphinx) || self.is_hero(Name::Mask);
        if counts && !self.run.free_spells.contains(&card.same) {
            self.run.free_spells.push(card.same);
        }
        self.spells.push(spell);
        let mut times = 1 + self.times(Name::WandOfWeirding);
        if card.cost <= 2 {
            times += self.times(Name::ForkingRod);
        }
        let crystal = target != NO_CARD && self.times(Name::CrystalBall) > 0;
        for _ in 0..times {
            self.spell_cast(); // those who like spells come first
            if target != NO_CARD && self.find(target).is_none() {
                continue; // the first one devoured it
            }
            self.effect(card.name, target);
            if self.find(target).is_some() {
                let gain =
                    2 * self.times(Name::BoilingBeaker) + self.is_hero(Name::PotionMaster) as i64;
                self.give(target, gain, gain, true);
                let old = self.card(target);
                if old.name == Name::SleepingPrincess {
                    let awake = self.cards.character(Name::AwokenPrincess, old.golden);
                    self.transform(target, awake);
                }
            }
        }
        if crystal {
            self.spell_used = false;
            for _ in 0..times {
                let slots = [5, 6, 0, 1, 2, 3, 4];
                let free = slots
                    .into_iter()
                    .find(|&slot| !self.taken(Zone::Shop, slot));
                if let Some(slot) = free {
                    if let Some(new) = self.offer(Kind::Spell, slot) {
                        self.add(new, Zone::Shop, slot);
                    }
                }
            }
        }
    }

    /// What characters make of any spell.
    fn spell_cast(&mut self) {
        self.run.spells_cast += 1;
        for id in self.ours() {
            let copies = self.card(id).copies();
            match self.card(id).name {
                Name::WizardsFamiliar => self.give(id, copies, copies, true),
                Name::SpellWeaver => self.give(id, copies, 0, true),
                Name::CinderElla => self.quest(id, 1),
                Name::Aon => {
                    for mage in self.ours() {
                        if self.is_a(mage, tribe::MAGE) {
                            self.give(mage, copies, 0, true);
                        }
                    }
                }
                _ => {}
            }
        }
        if self.is_hero(Name::Merlin) {
            let ours = self.ours();
            if !ours.is_empty() {
                let chosen = self.pick_item(&ours);
                self.give(chosen, 1, 1, true);
            }
        }
    }

    fn effect(&mut self, name: Name, target: Id) {
        use Name::*;
        match name {
            SugarAndSpice | WitchsBrew => self.give(target, 1, 1, true),
            ExpoNaturalGrowth => self.give(target, 0, 7, true),
            JekyllsConcoction => self.give(target, 3, 3, true),
            BurningPalm => self.give(target, 4, 0, true),
            Stoneskin => self.give(target, 0, 4, true),
            Fierceify => self.give(target, 10, 0, true),
            Gigantify => self.give(target, 0, 10, true),
            BeautysInfluence => {
                self.give(target, 0, 4, true);
                self.become_one(target, tribe::GOOD, tribe::EVIL);
            }

            MagicResearch | WizardsTest => {
                let amount = if name == MagicResearch { 1 } else { 4 };
                let before = self.item(target).brawl;
                self.give(target, amount, amount, false);
                let item = self.item_mut(target);
                let given = (item.brawl.0 - before.0, item.brawl.1 - before.1);
                item.if_won = sum(item.if_won, given);
            }
            LunasGrace => self.give(target, 3, 3, false),
            PotionOfHeroism => self.give(target, 2, 0, false),
            BlazeOfGlory => self.give(target, 10, 0, false),
            QueensGrace => self.give(target, 7, 7, false),

            ForbiddenFruit => {
                self.gold += 1;
                self.health -= 2;
            }
            LuckyCoin => self.gold += 1,
            FeedTheKraken => {
                self.remove(target);
                self.gold += 2;
            }
            TheEnd => {
                self.health += self.card(target).level;
                self.remove(target);
                self.gain_xp(1);
            }
            SpinningGold => self.gold *= 2,
            HealingPotion => self.health += 1,
            TurkishDelight | WishUponAStar => self.gain_xp(1),
            FreeRoll => self.roll(),
            RollTheDice => {
                let offers = self.offers();
                if let (false, Some(spot)) = (offers.is_empty(), self.free_spot()) {
                    let chosen = self.pick_item(&offers);
                    let item = self.item_mut(chosen);
                    (item.zone, item.slot) = spot;
                    (item.price, item.new) = (None, true);
                    self.give(chosen, 1, 1, true);
                }
            }
            ShrinkDrink => {
                for id in self.offers() {
                    self.set_cost(id, 1);
                }
            }
            CandyCannon => {
                for id in self.ours() {
                    if self.item(id).new {
                        self.give(id, 1, 1, true);
                    }
                }
            }
            BlessingOfAthena => {
                for id in self.ours() {
                    self.give(id, 1, 1, true);
                }
            }
            Valkyries => {
                for id in self.ours() {
                    self.give(id, 4, 0, false);
                }
            }
            GingerbreadParty => {
                self.run.offer_bonus = sum(self.run.offer_bonus, (1, 1));
                for id in self.offers() {
                    self.give(id, 1, 1, true);
                }
            }
            ShardOfTheIceQueen => {
                self.change(target, 0, tribe::EVIL);
                self.give(target, 1, 1, true);
            }
            TrueLovesKiss => self.change(target, 1, tribe::ALL),
            Mixawizzle => {
                let item = self.item(target);
                let before = item.before.unwrap_or(item.card);
                self.change(target, 1, tribe::ALL);
                let item = self.item_mut(target);
                if item.card != before {
                    item.before = Some(before);
                }
            }
            MasqueradeBall => {
                for id in self.offers() {
                    self.change(id, 1, tribe::ALL);
                }
            }
            EvilTwin => {
                if let Some(new) = self.receive(self.item(target).card) {
                    self.become_one(new, tribe::EVIL, tribe::GOOD);
                }
            }
            Knighthood => {
                // Not when a wand casts it a second time. Without a treasure.
                if self.card(target).upgrade.is_some() {
                    self.upgrade(target);
                }
            }
            DrinkMePotion => {
                for id in self.in_zone(Zone::Shop) {
                    self.remove(id);
                }
                for slot in 0..6 {
                    if let Some(new) = self.offer(Kind::Spell, slot) {
                        self.add(new, Zone::Shop, slot);
                    }
                }
            }
            GeniesWish => {
                // Any other spell, at a random target. It counts as two spells.
                let mut options = self.up_to(Kind::Spell, self.level);
                options.retain(|&card| self.cards.all[card].name != GeniesWish);
                self.cast_by_chance(options);
            }
            AllADream => self.find_hero(),
            HiHo => {
                let mut options = self.up_to(Kind::Character, self.level);
                options.retain(|&card| self.cards.all[card].tribes & tribe::DWARF != 0);
                let chosen = self.pick(&options);
                self.receive(chosen);
                for id in self.ours() {
                    if self.is_a(id, tribe::DWARF) {
                        self.give(id, 1, 1, true);
                    }
                }
            }
            _ => {}
        }
    }

    fn become_one(&mut self, id: Id, new: u32, old: u32) {
        let tribes = self.tribes(self.item(id));
        self.item_mut(id).tribes = Some(tribes & !old | new);
    }

    /// Transform into a random character of a level compared with the old one's.
    fn change(&mut self, id: Id, levels: i64, tribes: u32) {
        let mut options = self.of_level(Kind::Character, self.card(id).level + levels);
        if tribes != tribe::ALL {
            options.retain(|&card| self.cards.all[card].tribes & tribes != 0);
        }
        if !options.is_empty() {
            let new = self.pick(&options);
            self.transform(id, self.like(id, new));
        }
    }

    fn cast_by_chance(&mut self, mut options: Vec<usize>) {
        options.retain(|&spell| self.targets(spell).is_none_or(|found| !found.is_empty()));
        if options.is_empty() {
            return;
        }
        let spell = self.pick(&options);
        let found = self.targets(spell).unwrap_or_default();
        self.spell_cast();
        self.spells.push(spell);
        let target = if found.is_empty() {
            NO_CARD
        } else {
            self.pick_item(&found)
        };
        self.effect(self.cards.all[spell].name, target);
    }
}
