//! What a move is worth: every option is tried in a few worlds, each with its own chances.
//! The small network finishes the turn, a rival's board follows, and a second network
//! judges where that ends. A port of what brawlin/ahead.py does for each try.

use crate::cards::Cards;
use crate::chance::{Chance, Luck};
use crate::fight::{Fight, Fighter, Side};
use crate::player::{Choice, Layer, Mind, Turn, Way, BAGS, STATE};
use crate::shop::Shop;

/// The board of some player of the league. It is always the second side of a fight.
pub struct Rival {
    pub side: Side,
    pub fighters: Vec<Fighter>,
}

/// Boards of every round, and what it was worth to go out then. Later rounds use the last.
pub struct Rivals {
    pub boards: Vec<Vec<Rival>>,
    pub ends: Vec<f64>,
}

impl Rivals {
    pub fn new(boards: Vec<Vec<Rival>>, ends: Vec<f64>) -> Rivals {
        assert!(!boards.is_empty() && !ends.is_empty(), "no rounds");
        assert!(boards.iter().all(|round| !round.is_empty()), "no boards");
        Rivals { boards, ends }
    }

    fn some(&self, round: i64, luck: &mut Luck) -> &Rival {
        let boards = of_round(&self.boards, round);
        &boards[luck.pick(boards.len())]
    }
}

fn of_round<T>(rounds: &[T], round: i64) -> &T {
    &rounds[(round as usize).min(rounds.len()) - 1]
}

/// The critic of brawlin/train.py: guesses the reward at the end of the game.
pub struct Judge {
    state: Layer,
    cards: Vec<Layer>, // one for each bag
    bias: Vec<f32>,
    second: Layer,
    second_bias: Vec<f32>,
    guess: Vec<f32>,
    middle: f32,
}

impl Judge {
    /// The weights are in this order, one table after the other.
    pub fn new(vocabulary: usize, wide: usize, mut weights: &[f32]) -> Judge {
        let from = &mut weights;
        let judge = Judge {
            state: Layer::take(from, STATE, wide),
            cards: (0..BAGS)
                .map(|_| Layer::take(from, vocabulary, wide))
                .collect(),
            bias: Layer::take(from, 1, wide).weights,
            second: Layer::take(from, wide, wide),
            second_bias: Layer::take(from, 1, wide).weights,
            guess: Layer::take(from, wide, 1).weights,
            middle: Layer::take(from, 1, 1).weights[0],
        };
        assert!(weights.is_empty(), "weights left over");
        judge
    }

    fn guess(&self, state: &[f32; STATE], bags: &[Vec<usize>; BAGS]) -> f32 {
        let mut first = self.bias.clone();
        for (input, &value) in state.iter().enumerate() {
            self.state.add(input, value, &mut first);
        }
        for (bag, cards) in bags.iter().zip(&self.cards) {
            bag.iter()
                .for_each(|&card| cards.add(card, 1.0, &mut first));
        }
        let mut second = self.second_bias.clone();
        for (input, &value) in first.iter().enumerate() {
            self.second.add(input, value.max(0.0), &mut second);
        }
        let end = second.iter().zip(&self.guess);
        end.map(|(value, by)| value.max(0.0) * by).sum::<f32>() + self.middle
    }
}

/// Where a line ends: knocked out, and what that is worth, or at the start of a round.
pub enum End<'a> {
    Out(f64),
    Next(Box<Shop<'a>>),
}

/// Never changes, so any number of threads can use it at once.
pub struct Search<'a> {
    cards: &'a Cards,
    judge: Judge,
    rivals: Rivals,
}

impl<'a> Search<'a> {
    pub fn new(cards: &'a Cards, judge: Judge, rivals: Rivals) -> Self {
        Search {
            cards,
            judge,
            rivals,
        }
    }

    /// Where these options lead in every world: a row for each option. They are numbers
    /// in the list of `Mind::think`; without any, all are tried. A world has the same
    /// seed for every option, so they get the same luck as far as possible.
    pub fn run(
        &self,
        mind: &Mind,
        turn: &Turn,
        shop: &Shop<'a>,
        options: &[usize],
        rounds: usize,
        worlds: &[u64],
    ) -> Vec<End<'a>> {
        let choices = mind.think(turn, shop).choices;
        let all: Vec<usize> = (0..choices.len()).collect();
        let tried = if options.is_empty() { &all } else { options };
        let mut found = Vec::with_capacity(tried.len() * worlds.len());
        for &option in tried {
            for &seed in worlds {
                found.push(self.line(mind, turn, shop, &choices[option], rounds, seed));
            }
        }
        found
    }

    /// In the reward of the training.
    pub fn value(&self, mind: &Mind, end: &End) -> f64 {
        match end {
            End::Out(value) => *value,
            End::Next(shop) => {
                let (state, bags) = mind.glance(shop);
                self.judge.guess(&state, &bags) as f64
            }
        }
    }

    /// Plays on after this option, once.
    fn line(
        &self,
        mind: &Mind,
        turn: &Turn,
        shop: &Shop<'a>,
        choice: &Choice,
        rounds: usize,
        seed: u64,
    ) -> End<'a> {
        self.finish(mind, Line::new(mind, turn, shop, choice, seed), rounds)
    }

    /// Lines as in `run`, that wait where only places are left to change.
    pub fn start(
        &self,
        mind: &Mind,
        turn: &Turn,
        shop: &Shop<'a>,
        options: &[usize],
        worlds: &[u64],
    ) -> Vec<Line<'a>> {
        let choices = mind.think(turn, shop).choices;
        let mut found = Vec::with_capacity(options.len() * worlds.len());
        for &option in options {
            for &seed in worlds {
                found.push(Line::new(mind, turn, shop, &choices[option], seed));
            }
        }
        found
    }

    /// The rest of the turn, the fight, and more rounds if there are to be any.
    pub fn finish(&self, mind: &Mind, line: Line<'a>, rounds: usize) -> End<'a> {
        let Line {
            mut shop,
            mut turn,
            mut world,
        } = line;
        for _ in 0..rounds {
            while !shop.is_over() {
                shop.apply(mind.choose(&mut turn, &shop));
            }
            let (ours, mut fighters) = shop.side(0);
            let rival = self.rivals.some(shop.round, &mut world);
            fighters.extend(rival.fighters.iter().cloned());
            let luck = Luck::new(Chance::Seed(world.seed()));
            let sides = [ours, rival.side.clone()];
            let mut fight = Fight::new(self.cards, sides, fighters, luck);
            let outcome = fight.run();
            shop.fought(&fight, 0, outcome);
            if shop.health <= 0 {
                return End::Out(*of_round(&self.rivals.ends, shop.round));
            }
            shop.next_round();
        }
        End::Next(Box::new(shop))
    }
}

/// An option in one world, up to the end of the turn. Someone may say where everyone is
/// to stand (`Turn::place`) before the search goes on with it.
pub struct Line<'a> {
    pub shop: Shop<'a>,
    pub turn: Turn,
    world: Luck<'a>,
}

impl<'a> Line<'a> {
    fn new(mind: &Mind, turn: &Turn, shop: &Shop<'a>, choice: &Choice, seed: u64) -> Self {
        // The shop has its own luck: however often it is used, the rivals stay the same.
        let mut world = Luck::new(Chance::Seed(seed));
        let mut shop = shop.clone();
        shop.luck = Luck::new(Chance::Seed(world.seed()));
        let mut turn = turn.follow(shop.round, choice);
        if choice.way != Way::EndTurn {
            shop.apply(choice.step);
        }
        while !shop.is_over() && !turn.is_ending(&shop) {
            shop.apply(mind.choose(&mut turn, &shop));
        }
        Line { shop, turn, world }
    }
}
