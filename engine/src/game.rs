//! A whole game: a port of brawlin/game.py, which explains the rules. Nobody plays in
//! here: whoever asks for moves gives them, for any player whose turn is not over. The
//! fights follow once everyone is ready.

use crate::cards::{Cards, Kind};
use crate::chance::{Chance, Luck};
use crate::fight::Outcome;
use crate::shop::{brawl, Move, Shop};

const MAX_MOVES: i64 = 300; // in one round; then the time is up
const MAX_ROUNDS: i64 = 40; // then health decides

#[derive(Clone)]
pub struct Seat<'a> {
    pub shop: Shop<'a>,
    /// The last round we fought each other, by seat. 0 for never.
    pub met: Vec<i64>,
    /// The round that knocked us out.
    pub out: Option<i64>,
    /// Moves this round.
    pub moves: i64,
    /// Done with the shop.
    pub ready: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Fought {
    pub seats: (usize, usize),
    pub outcome: Outcome,
    /// The second one was out already.
    pub ghost: bool,
}

#[derive(Clone)]
pub struct Game<'a> {
    pub luck: Luck<'a>,
    pub seats: Vec<Seat<'a>>,
    pub order: Vec<usize>,
    pub round: i64,
    pub over: bool,
    /// Those of the last round.
    pub fights: Vec<Fought>,
}

impl<'a> Game<'a> {
    /// Without heroes, everyone gets a different one that the engine knows.
    pub fn new(cards: &'a Cards, heroes: &[usize], players: usize, seed: u64) -> Self {
        assert!(
            players >= 2 && players.is_multiple_of(2),
            "not an even number of players"
        );
        let mut luck = Luck::new(Chance::Seed(seed));
        let heroes = match heroes {
            [] => luck.sample(cards.heroes.clone(), players),
            given => given.to_vec(),
        };
        assert!(heroes.len() == players, "not a hero for everyone");
        let seats = heroes.into_iter().map(|hero| {
            let known = &cards.all[hero];
            assert!(known.kind == Kind::Hero, "not a hero");
            let own = Luck::new(Chance::Seed(luck.seed()));
            Seat {
                shop: Shop::new(cards, Some(hero), own, known.health),
                met: vec![0; players],
                out: None,
                moves: 0,
                ready: false,
            }
        });
        let seats = seats.collect();
        let order = luck.sample((0..players).collect(), players);
        let mut game = Game {
            luck,
            seats,
            order,
            round: 0,
            over: false,
            fights: vec![],
        };
        game.go_on();
        game
    }

    /// The same game from here on, with other chances.
    pub fn copy(&self, seed: u64) -> Self {
        let mut new = self.clone();
        new.luck = Luck::new(Chance::Seed(seed));
        for seat in &mut new.seats {
            seat.shop.luck = Luck::new(Chance::Seed(new.luck.seed()));
        }
        new
    }

    /// Those who have to move before the game goes on.
    pub fn waiting(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.seats.len()).filter(|&seat| !self.over && !self.seats[seat].ready)
    }

    /// A legal move for one player, by its number.
    pub fn apply(&mut self, seat: usize, chosen: usize) {
        let step = self.seats[seat].shop.moves()[chosen];
        self.play(seat, step);
    }

    /// The same with the move itself. It is not checked.
    pub fn play(&mut self, seat: usize, step: Move) {
        let seat = &mut self.seats[seat];
        assert!(!self.over && !seat.ready, "not this player's turn");
        seat.shop.apply(step);
        seat.moves += 1;
        seat.ready = seat.shop.done || seat.moves == MAX_MOVES;
        self.go_on();
    }

    /// Fights and new rounds, until someone has to move.
    fn go_on(&mut self) {
        while !self.over && self.seats.iter().all(|seat| seat.ready) || self.round == 0 {
            if self.round > 0 {
                self.fight();
            }
            self.over = self.living().count() <= 1 || self.round >= MAX_ROUNDS;
            if !self.over {
                self.round += 1;
                for seat in self.seats.iter_mut().filter(|seat| seat.out.is_none()) {
                    // Skip, the Time Skipper sits out round 1.
                    seat.ready = seat.shop.round >= self.round;
                    seat.moves = 0;
                    if !seat.ready {
                        seat.shop.next_round();
                    }
                }
            }
        }
    }

    fn living(&self) -> impl Iterator<Item = usize> + '_ {
        self.order
            .iter()
            .copied()
            .filter(|&seat| self.seats[seat].out.is_none())
    }

    fn fight(&mut self) {
        self.fights.clear();
        for (one, other) in self.pairs() {
            let seed = self.luck.seed();
            let ghost = self.seats[other].out.is_some();
            let [a, b] = self
                .seats
                .get_disjoint_mut([one, other])
                .expect("two players");
            (a.met[other], b.met[one]) = (self.round, self.round);
            let outcome = brawl(&mut a.shop, &mut b.shop, seed, ghost);
            self.fights.push(Fought {
                seats: (one, other),
                outcome,
                ghost,
            });
        }
        for seat in &mut self.seats {
            if seat.out.is_none() && seat.shop.health <= 0 {
                seat.out = Some(self.round);
            }
        }
    }

    /// Who fights whom this round. A ghost comes second.
    fn pairs(&mut self) -> Vec<(usize, usize)> {
        let mut living: Vec<usize> = self.living().collect();
        if living.len() == self.order.len() {
            return self.in_turn();
        }
        if living.len() % 2 == 1 {
            living.push(self.standing()[living.len()]);
        }
        let count = living.len();
        let living = self.luck.sample(living, count);
        let mut best = (f64::INFINITY, vec![]);
        self.match_up(&living, 0.0, &mut vec![], &mut best);
        let alive = |seat: usize| self.seats[seat].out.is_none();
        best.1
            .into_iter()
            .map(|(a, b)| if alive(a) { (a, b) } else { (b, a) })
            .collect()
    }

    /// The usual timetable: one stays put, the others move along.
    fn in_turn(&self) -> Vec<(usize, usize)> {
        let mut circle = self.order.clone();
        let turn = (self.round - 1) as usize % (circle.len() - 1);
        circle[1..].rotate_left(turn);
        let half = circle.len() / 2;
        circle[..half]
            .iter()
            .copied()
            .zip(circle[half..].iter().rev().copied())
            .collect()
    }

    /// Tries every way to pair them. Meeting again soon counts far more than meeting
    /// again later. All costs are sums of powers of 2, so their order does not matter.
    fn match_up(
        &self,
        left: &[usize],
        cost: f64,
        pairs: &mut Vec<(usize, usize)>,
        best: &mut (f64, Vec<(usize, usize)>),
    ) {
        let Some((&first, others)) = left.split_first() else {
            if cost < best.0 {
                *best = (cost, pairs.clone());
            }
            return;
        };
        for (at, &other) in others.iter().enumerate() {
            let rest = [&others[..at], &others[at + 1..]].concat();
            let since = self.seats[first].met[other] - self.round;
            pairs.push((first, other));
            self.match_up(&rest, cost + 2f64.powi(since as i32), pairs, best);
            pairs.pop();
        }
    }

    /// Best first. Those who went out in the same round are ranked by health.
    pub fn standing(&self) -> Vec<usize> {
        let mut order = self.order.clone();
        let rank = |&seat: &usize| {
            let seat = &self.seats[seat];
            (seat.out.unwrap_or(MAX_ROUNDS + 1), seat.shop.health)
        };
        order.sort_by(|a, b| rank(b).cmp(&rank(a)));
        order
    }

    /// Everything but the shops, for fast_game.py.
    pub fn write(&self) -> Vec<i64> {
        let mut out = vec![self.round, self.over as i64, self.luck.count as i64];
        out.extend(self.order.iter().map(|&seat| seat as i64));
        out.extend(self.standing().iter().map(|&seat| seat as i64));
        for seat in &self.seats {
            out.extend([seat.out.unwrap_or(0), seat.moves, seat.ready as i64]);
            out.extend(&seat.met);
        }
        for fight in &self.fights {
            let Outcome {
                winner,
                damage,
                attacks,
                ..
            } = fight.outcome;
            out.extend([fight.seats.0 as i64, fight.seats.1 as i64]);
            out.extend([winner.map_or(-1, |winner| winner as i64), damage, attacks]);
            out.push(fight.ghost as i64);
        }
        out
    }
}
