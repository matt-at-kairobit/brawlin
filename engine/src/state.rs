//! A shop as a row of numbers, for fast_shop.py: all that it needs to go on from there.
//! And what cards mean to players, from fast_player.py.

use crate::cards::{Aura, Cards};
use crate::chance::Luck;
use crate::rate::{Blessing, Change, Meaning, Own};
use crate::shop::{Gift, Pick, Shop, Zone};
use crate::Reader;

fn number(card: Option<usize>) -> i64 {
    card.map_or(-1, |card| card as i64)
}

pub fn write(shop: &Shop) -> Vec<i64> {
    let run = &shop.run;
    let mut out = vec![
        number(shop.hero),
        shop.round,
        shop.gold,
        shop.level,
        shop.xp,
    ];
    out.extend([shop.health, shop.income, shop.bought]);
    out.extend([shop.locked, shop.done, shop.spell_used, run.one_level].map(i64::from));
    out.extend([
        run.next_gold,
        run.next_xp,
        run.cheaper,
        run.kills,
        run.consoled as i64,
    ]);
    out.extend([run.offer_bonus.0, run.offer_bonus.1, run.monster_attack]);
    out.extend([
        run.puffs.0,
        run.puffs.1,
        run.spells_cast,
        run.spell_discount,
    ]);
    out.extend([run.royals_upgraded, shop.moves_left]);
    out.push(shop.spells.len() as i64);
    out.extend(shop.spells.iter().map(|&card| card as i64));
    for names in [&run.free_spells, &run.finished_quests] {
        let mut names = names.clone();
        names.sort_unstable();
        out.push(names.len() as i64);
        out.extend(names.iter().map(|&name| name as i64));
    }
    out.push(run.gifts.len() as i64);
    for gift in &run.gifts {
        let stats = gift.stats.unwrap_or_default();
        out.extend([number(gift.card), gift.level]);
        out.extend([gift.stats.is_some() as i64, stats.0, stats.1]);
    }
    out.push(shop.items.len() as i64);
    for item in &shop.items {
        out.extend([item.card as i64, item.zone as i64, item.slot as i64]);
        out.extend([item.attack, item.health, item.brawl.0, item.brawl.1]);
        out.extend([
            item.if_won.0,
            item.if_won.1,
            item.price.unwrap_or(-1),
            item.counter,
        ]);
        out.push(item.tribes.map_or(-1, i64::from));
        out.extend([item.new as i64, number(item.before)]);
    }
    out.push(shop.picks.len() as i64);
    for pick in &shop.picks {
        out.extend([pick.skip_gold, pick.options.len() as i64]);
        out.extend(pick.options.iter().map(|&card| card as i64));
    }
    out
}

pub fn read<'a>(cards: &'a Cards, numbers: &[i64], luck: Luck<'a>) -> Shop<'a> {
    let from = &mut Reader(numbers.iter());
    let card = |from: &mut Reader| {
        let card = usize::try_from(from.next()).ok();
        assert!(
            card.is_none_or(|card| card < cards.all.len()),
            "no such card"
        );
        card
    };
    let flag = |from: &mut Reader| from.next() != 0;
    let two = |from: &mut Reader| (from.next(), from.next());
    let names = |from: &mut Reader| (0..from.next()).map(|_| from.next() as usize).collect();

    let hero = card(from);
    let mut shop = Shop::new(cards, None, luck, 0);
    shop.hero = hero;
    (shop.round, shop.gold, shop.level) = (from.next(), from.next(), from.next());
    (shop.xp, shop.health, shop.income) = (from.next(), from.next(), from.next());
    (shop.bought, shop.locked, shop.done) = (from.next(), flag(from), flag(from));
    shop.spell_used = flag(from);
    let run = &mut shop.run;
    run.one_level = flag(from);
    (run.next_gold, run.next_xp, run.cheaper) = (from.next(), from.next(), from.next());
    (run.kills, run.consoled, run.offer_bonus) = (from.next(), from.next() as usize, two(from));
    (run.monster_attack, run.puffs) = (from.next(), two(from));
    (run.spells_cast, run.spell_discount) = (from.next(), from.next());
    (run.royals_upgraded, shop.moves_left) = (from.next(), from.next());
    shop.spells = from.list(cards);
    (run.free_spells, run.finished_quests) = (names(from), names(from));
    for _ in 0..from.next() {
        let (card, level, known, stats) = (card(from), from.next(), flag(from), two(from));
        run.gifts.push(Gift {
            card,
            level,
            stats: known.then_some(stats),
        });
    }
    for _ in 0..from.next() {
        let card_here = from.card(cards);
        let zone = match from.next() {
            1 => Zone::Character,
            3 => Zone::Treasure,
            5 => Zone::Hand,
            6 => Zone::Shop,
            other => panic!("no such zone: {other}"),
        };
        let slot = from.next() as usize;
        assert!(slot < zone.slots(), "no such slot");
        let id = shop.add(card_here, zone, slot);
        let item = shop.item_mut(id);
        ((item.attack, item.health), item.brawl) = (two(from), two(from));
        item.if_won = two(from);
        item.price = Some(from.next()).filter(|&price| price >= 0);
        item.counter = from.next();
        item.tribes = u32::try_from(from.next()).ok();
        (item.new, item.before) = (flag(from), card(from));
    }
    for _ in 0..from.next() {
        let (skip_gold, options) = (from.next(), from.list(cards));
        assert!(!options.is_empty(), "a choice without options");
        shop.picks.push(Pick { options, skip_gold });
    }
    shop
}

pub fn shown(shop: &Shop) -> Vec<i64> {
    let mut out = Vec::with_capacity(6 * shop.items.len());
    for (item, (attack, health)) in shop.items.iter().zip(shop.stats()) {
        let marks = shop.marks(item);
        out.extend([attack, health, marks.cost]);
        out.extend([marks.movable, marks.pair, marks.triple].map(i64::from));
    }
    out
}

/// A line of `meanings` in fast_player.py.
pub fn meaning(line: &str) -> Meaning {
    let mut fields = line
        .split('\t')
        .map(|field| field.parse::<f64>().expect("a number"));
    let mut real = || fields.next().expect("a line that ends too early");
    let (helped, idle) = (real(), real());
    let mut next = || real() as i64;
    let aura = |tribes: i64, attack, health| Aura {
        tribes: u32::try_from(tribes).ok(), // -1 for everyone
        attack,
        health,
    };
    let needs = next() as u32;
    let (kind, tribes, attack, health, percent) = (next(), next(), next(), next(), next());
    let blessing = (kind != 0).then(|| Blessing {
        all: kind == 1,
        bonus: aura(tribes, attack, health),
        worth: percent as f64 / 100.0,
    });
    let (transforms, changes, levels, wanted) = (next() != 0, next() != 0, next(), next());
    let extra = (next(), next());
    let change = Change {
        levels,
        tribes: wanted as u32,
        extra,
    };
    let own = match (next(), next(), next()) {
        (0, ..) => Own::Nothing,
        (1, ..) => Own::Everything,
        (2, attack, health) => Own::IfHurt(attack, health),
        (3, attack, health) => Own::ForTreasures(attack, health),
        (other, ..) => panic!("no such bonus: {other}"),
    };
    let (whom, points) = (next(), next());
    Meaning {
        helped,
        idle,
        needs,
        blessing,
        transforms,
        change: changes.then_some(change),
        own,
        other_support: (aura(whom, 0, 0), points as f64),
        double_slay: next() != 0,
        fragile: next() != 0,
        number: next() as usize,
    }
}
