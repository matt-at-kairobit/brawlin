//! The card catalog, as Python hands it over: see `table` in brawlin/fast.py.

use std::collections::HashMap;

macro_rules! names {
    ($($name:ident = $text:literal),* $(,)?) => {
        /// The cards that the rules treat by name.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u8)]
        pub enum Name { Other, $($name),* }
        const NAMES: &[(&str, Name)] = &[$(($text, Name::$name)),*];
    };
}

names! {
    // Characters
    AshwoodElm = "Ashwood Elm", Angry = "Angry", Aon = "Aon", BabaYaga = "Baba Yaga",
    BabyBear = "Baby Bear", BabyPuff = "Baby Puff Puff", BeardedVulture = "Bearded Vulture",
    BigPig = "Big Pig", BlackCat = "Black Cat", BravePrincess = "Brave Princess",
    BurnBeard = "Burn Beard", Cat = "Cat", Chupacabra = "The Chupacabra", Copycat = "Copycat",
    CourtWizard = "Court Wizard", Crafty = "Crafty", DarkwoodCreeper = "Darkwood Creeper",
    Doombreath = "Doombreath", Dubly = "Dubly", EmpressPea = "Empress Pea",
    FeastingDragon = "Feasting Dragon", FriendlySpirit = "Friendly Spirit",
    GoodBoy = "Good Boy", GreatPumpkin = "The Great Pumpkin", Greedy = "Greedy",
    HeartwoodGuardian = "Heartwood Guardian", Hercules = "Hercules",
    Hippocampus = "Hungry Hungry Hippocampus", HumptyDumpty = "Humpty Dumpty",
    Jormungand = "Jormungand", Juliet = "Juliet", KingArthur = "King Arthur",
    KittyCutpurse = "Kitty Cutpurse", Lancelot = "Lancelot",
    LightningDragon = "Lightning Dragon", Lordy = "Lordy", Lucky = "Lucky",
    MamaBear = "Mama Bear", Medusa = "Medusa", Nutcracker = "The Nutcracker",
    OgrePrincess = "Ogre Princess", OniTyrant = "Oni Tyrant", PapaBear = "Papa Bear",
    Pig = "Pig", Polywoggle = "Polywoggle", PrincessPeep = "Princess Peep",
    PrizedPig = "Prized Pig", PuffPuff = "Puff Puff", QueenOfHearts = "Queen of Hearts",
    RiverwishMermaid = "Riverwish Mermaid", RobinWood = "Robin Wood", Romeo = "Romeo",
    RottenAppletree = "Rotten Appletree", ShadowAssassin = "Shadow Assassin", Sheep = "Sheep",
    SoltakAncient = "Soltak Ancient", SouthernSiren = "Southern Siren", Statue = "Statue",
    ThreeBigPigs = "Three Big Pigs", TimeFlies = "Time Flies", Triply = "Triply",
    TrojanDonkey = "Trojan Donkey", TweedleDee = "Tweedle Dee", TweedleDum = "Tweedle Dum",
    VainPire = "Vain-Pire", WaterWraith = "Water Wraith", WhiteStag = "The White Stag",
    Wombats = "Wombats in Disguise", WretchedMummy = "Wretched Mummy",
    // Treasures
    AncientSarcophagus = "Ancient Sarcophagus", BadMoon = "Bad Moon",
    BountyBoard = "Bounty Board", CloakOfTheAssassin = "Cloak of the Assassin",
    CoinOfCharon = "Coin of Charon", CorruptedHeartwood = "Corrupted Heartwood",
    CursedThrone = "Cursed Throne", DraculasSaber = "Dracula's Saber",
    EasterEgg = "Easter Egg", EvilEye = "Evil Eye", EyeOfAres = "Eye of Ares",
    FairyQueensWand = "Fairy Queen's Wand", ForkingRod = "Forking Rod",
    HauntedHelm = "Haunted Helm", HermesSandals = "Hermes' Sandals",
    HornOfOlympus = "Horn of Olympus", IvoryOwl = "Ivory Owl",
    JumpingBeans = "Jack's Jumping Beans", MagicSword = "Magic Sword +100", Mimic = "Mimic",
    MirrorMirror = "Mirror Mirror", MonkeysPaw = "Monkey's Paw",
    MonsterManual = "Monster Manual", NeedleNoseDaggers = "Needle Nose Daggers",
    NobleSteed = "Noble Steed", PhoenixFeather = "Phoenix Feather",
    Reduplicator = "Reduplicator", RingOfMeteors = "Ring of Meteors",
    RingOfThunder = "Ring of Thunder", RoundTable = "The Round Table",
    ShepherdsSling = "Shepherd's Sling", SingingSword = "The Singing Sword",
    SpearOfAchilles = "Spear of Achilles", Sting = "Sting",
    SummoningPortal = "Summoning Portal", SwordOfFireAndIce = "Sword of Fire and Ice",
    TellTaleQuiver = "Tell Tale Quiver", UglyGoslingHelm = "Ugly Gosling Helm",
    WandOfWeirding = "Wand of Weirding", WorldTree = "The World Tree",
    // Spells
    Earthquake = "Earthquake", FallingStars = "Falling Stars", Fireball = "Fireball",
    Fog = "Fog", HermesBeans = "Hermes' Magic Beans", LightningBolt = "Lightning Bolt",
    Pigomorph = "Pigomorph", PoisonApple = "Poison Apple", Shrivel = "Shrivel",
    Smite = "Smite", ToilAndTrouble = "Toil and Trouble",
    // Heroes
    Beauty = "Beauty", CelestialTiger = "Celestial Tiger", Charon = "Charon",
    FallenAngel = "Fallen Angel", Fates = "The Fates", Geppetto = "Geppetto",
    JacksGiant = "Jack's Giant", Muerte = "Muerte", Pup = "Pup the Magic Dragon",
    SadDracula = "Sad Dracula", TrophyHunter = "Trophy Hunter",
}

pub const NAME_COUNT: usize = NAMES.len() + 1;

/// Tribes and keywords are bits, in the order of catalog.py.
pub mod tribe {
    pub const ANIMAL: u32 = 1;
    pub const MONSTER: u32 = 1 << 1;
    pub const DWARF: u32 = 1 << 5;
    pub const TREANT: u32 = 1 << 6;
    pub const ROYAL: u32 = 1 << 10;
    pub const GOOD: u32 = 1 << 11;
    pub const EVIL: u32 = 1 << 12;
    pub const ALL: u32 = (1 << 27) - 1;
}
pub mod keyword {
    pub const FLYING: u32 = 1 << 2;
    pub const RANGED: u32 = 1 << 3;
    pub const LAST_BREATH: u32 = 1 << 4;
    pub const QUEST: u32 = 1 << 5;
    pub const SUPPORT: u32 = 1 << 6;
    pub const SLAY: u32 = 1 << 7;
}

/// A constant bonus that a card's text gives.
#[derive(Clone, Copy, Debug)]
pub struct Aura {
    tribes: Option<u32>, // everyone if none
    pub attack: i64,
    pub health: i64,
}

impl Aura {
    pub fn helps(&self, tribes: u32) -> bool {
        self.tribes.is_none_or(|wanted| wanted & tribes != 0)
    }
}

#[derive(Clone, Debug)]
pub struct Card {
    pub name: Name,
    pub same: usize, // the same number for every card with this name
    pub attack: i64,
    pub health: i64,
    pub level: i64,
    pub cost: i64,
    pub golden: bool,
    pub tribes: u32,
    pub keywords: u32,
    pub puff: bool,
    pub aura: Option<Aura>,
    pub support: Option<Aura>,
}

pub struct Cards {
    pub all: Vec<Card>,
    /// Characters by name that are not golden: some summoned ones exist in several sizes.
    plain: Vec<Vec<usize>>,
    /// What chance can bring, plain and golden.
    pub pool: [Vec<usize>; 2],
    named: [usize; NAME_COUNT], // `same` of the names above
}

const NOWHERE: usize = usize::MAX;

impl Cards {
    /// One card a line, with tabs between the fields.
    pub fn parse(text: &str) -> Result<Cards, String> {
        let mut same: HashMap<&str, usize> = HashMap::new();
        let mut cards = Cards {
            all: vec![],
            plain: vec![],
            pool: [vec![], vec![]],
            named: [NOWHERE; NAME_COUNT],
        };
        for (index, line) in text.lines().enumerate() {
            let (text, rest) = line.split_once('\t').ok_or("a line without fields")?;
            let numbers = rest
                .split('\t')
                .map(|field| field.parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| format!("line {}: {error}", index + 1))?;
            let [attack, health, level, cost, character, golden, drawn, tribes, keywords, ref bonuses @ ..] =
                numbers[..]
            else {
                return Err(format!("line {}: too few fields", index + 1));
            };
            if bonuses.len() != 6 {
                return Err(format!(
                    "line {}: {} bonus fields",
                    index + 1,
                    bonuses.len()
                ));
            }
            // -2 for no bonus, -1 for one that helps everyone
            let aura = |found: &[i64]| {
                (found[0] != -2).then(|| Aura {
                    tribes: (found[0] != -1).then_some(found[0] as u32),
                    attack: found[1],
                    health: found[2],
                })
            };
            let name = NAMES
                .iter()
                .find(|(known, _)| *known == text)
                .map_or(Name::Other, |found| found.1);
            let next = same.len();
            let number = *same.entry(text).or_insert(next);
            if number == cards.plain.len() {
                cards.plain.push(vec![]);
            }
            if name != Name::Other {
                cards.named[name as usize] = number;
            }
            if character != 0 && golden == 0 {
                cards.plain[number].push(index);
            }
            if drawn != 0 {
                cards.pool[(golden != 0) as usize].push(index);
            }
            cards.all.push(Card {
                name,
                same: number,
                attack,
                health,
                level,
                cost,
                golden: golden != 0,
                tribes: tribes as u32,
                keywords: keywords as u32,
                puff: text.ends_with("Puff Puff"),
                aura: aura(&bonuses[..3]),
                support: aura(&bonuses[3..]),
            });
        }
        Ok(cards)
    }

    /// The first plain character by this name that is as wanted.
    pub fn plain(&self, name: Name, wanted: impl Fn(&Card) -> bool) -> usize {
        let same = self.named[name as usize];
        assert!(same != NOWHERE, "no card called {name:?}");
        let found = self.plain[same]
            .iter()
            .find(|&&card| wanted(&self.all[card]));
        *found.unwrap_or_else(|| panic!("no {name:?} like that"))
    }

    /// The same character, but not golden. Triply is always golden.
    pub fn plain_version(&self, card: usize) -> usize {
        let known = &self.plain[self.all[card].same];
        match known.first() {
            Some(&plain) if self.all[card].golden => plain,
            _ => card,
        }
    }
}
