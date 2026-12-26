//! What chance decides. fast.py has the same generator, so that both engines can play
//! the same fight with the same luck.

#[derive(Clone)]
pub enum Chance<'a> {
    Seed(u64),
    /// The choices of a fight that has been played: which option each time.
    Script(&'a [i64]),
}

#[derive(Clone)]
pub struct Luck<'a> {
    chance: Chance<'a>,
    /// How many choices there were.
    pub count: usize,
    /// The script did not fit the fight.
    pub lost: bool,
}

impl<'a> Luck<'a> {
    pub fn new(chance: Chance<'a>) -> Self {
        Luck {
            chance,
            count: 0,
            lost: false,
        }
    }

    /// One of this many options, by number.
    pub fn pick(&mut self, options: usize) -> usize {
        assert!(options > 0, "nothing to choose from");
        self.count += 1;
        match &mut self.chance {
            Chance::Seed(state) => ((next(state) as u128 * options as u128) >> 64) as usize,
            Chance::Script(script) => match script.get(self.count - 1) {
                Some(&chosen) if (0..options as i64).contains(&chosen) => chosen as usize,
                _ => {
                    self.lost = true;
                    0
                }
            },
        }
    }

    /// Some of these, each at most once.
    pub fn sample(&mut self, mut options: Vec<usize>, count: usize) -> Vec<usize> {
        let count = count.min(options.len());
        (0..count)
            .map(|_| options.remove(self.pick(options.len())))
            .collect()
    }

    /// For someone who gets luck of their own.
    pub fn seed(&mut self) -> u64 {
        let Chance::Seed(state) = &mut self.chance else {
            panic!("a script has no seeds");
        };
        self.count += 1;
        next(state)
    }
}

/// SplitMix64.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
