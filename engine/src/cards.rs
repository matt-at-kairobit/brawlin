//! The card catalog, as Python hands it over: see `table` in brawlin/fast.py.

use std::collections::HashMap;

macro_rules! names {
    ($($name:ident = $text:literal),* $(,)?) => {
        /// The cards that the rules treat by name.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(u16)]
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
    CourtWizard = "Court Wizard", Crafty = "Crafty", Cupid = "Cupid",
    DarkwoodCreeper = "Darkwood Creeper", Echowood = "Echowood",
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
    // In the shop
    ShoulderFaeries = "Shoulder Faeries", GingerbreadKnight = "Gingerbread Knight",
    ScionOfTheStorm = "Scion of the Storm", PrincessWight = "Princess Wight",
    HappyLittleTree = "Happy Little Tree", LonelyPrince = "Lonely Prince",
    FrogPrince = "Frog Prince", SleepingPrincess = "Sleeping Princess",
    AwokenPrincess = "Awoken Princess", WizardsFamiliar = "Wizard's Familiar",
    SpellWeaver = "Spell Weaver", CinderElla = "Cinder-Ella", Nian = "Nian, Sea Terror",
    BlindMouse = "Blind Mouse", GoldenChicken = "Golden Chicken", TestDummy = "Test Dummy",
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
    // In the shop
    FoolsGold = "Fool's Gold", BigBookOfSpells = "Big Book of Spells",
    OldToad = "Staff of the Old Toad", FairyTail = "Fairy Tail",
    EmbiggeningStone = "Embiggening Stone", MerlinsHat = "Merlin's Hat",
    MoonsongHorn = "Moonsong Horn", SpinningWheel = "Spinning Wheel",
    PiggieBank = "Piggie Bank", RingOfRegeneration = "Ring of Regeneration",
    GlovesOfThieving = "Gloves of Thieving", HolyGrail = "The Holy Grail",
    SecretStash = "Secret Stash", KrampusSleigh = "Krampus' Sleigh",
    LockedChest = "Locked Chest", PandorasBox = "Pandora's Box", SkyCastle = "Sky Castle",
    MagicRunes = "Magic Runes", TreasureMap = "Treasure Map", FancyPants = "Fancy Pants",
    DarkContract = "Dark Contract", HandOfMidas = "Hand of Midas",
    SkippingStone = "Skip's Skipping Stone", CrystalBall = "Crystal Ball",
    BoilingBeaker = "Boiling Beaker",
    // Spells
    Earthquake = "Earthquake", FallingStars = "Falling Stars", Fireball = "Fireball",
    Fog = "Fog", HermesBeans = "Hermes' Magic Beans", LightningBolt = "Lightning Bolt",
    Pigomorph = "Pigomorph", PoisonApple = "Poison Apple", Shrivel = "Shrivel",
    Smite = "Smite", ToilAndTrouble = "Toil and Trouble",
    // In the shop
    SugarAndSpice = "Sugar and Spice", WitchsBrew = "Witch's Brew",
    BeautysInfluence = "Beauty's Influence", ExpoNaturalGrowth = "Expo-Natural Growth",
    JekyllsConcoction = "Jekyll's Concoction", BurningPalm = "Burning Palm",
    Stoneskin = "Stoneskin", Fierceify = "Fierceify", Gigantify = "Gigantify",
    MagicResearch = "Magic Research", LunasGrace = "Luna's Grace",
    PotionOfHeroism = "Potion of Heroism", BlazeOfGlory = "Blaze of Glory",
    QueensGrace = "Queen's Grace", WizardsTest = "Wizard's Test",
    ShardOfTheIceQueen = "Shard of the Ice Queen", EvilTwin = "Evil Twin",
    Mixawizzle = "Mixawizzle", TrueLovesKiss = "True Love's Kiss",
    FeedTheKraken = "Feed the Kraken", TheEnd = "The End", CrocBait = "Croc Bait",
    Knighthood = "Knighthood", ForbiddenFruit = "Forbidden Fruit", LuckyCoin = "Lucky Coin",
    SpinningGold = "Spinning Gold", HealingPotion = "Healing Potion",
    TurkishDelight = "Turkish Delight", WishUponAStar = "Wish Upon a Star",
    FreeRoll = "Free Roll", RollTheDice = "Roll the Dice", ShrinkDrink = "Shrink Drink",
    CandyCannon = "Candy Cannon", BlessingOfAthena = "Blessing of Athena",
    Valkyries = "Ride of the Valkyries", GingerbreadParty = "Gingerbread Party",
    MasqueradeBall = "Masquerade Ball", DrinkMePotion = "Drink Me Potion",
    GeniesWish = "Genie's Wish", AllADream = "It Was All a Dream", HiHo = "Hi Ho!",
    Kidnap = "Kidnap", RecklessWager = "Reckless Wager", ForGlory = "For Glory!",
    // Heroes
    Beauty = "Beauty", CelestialTiger = "Celestial Tiger", Charon = "Charon",
    FallenAngel = "Fallen Angel", Fates = "The Fates", Geppetto = "Geppetto",
    JacksGiant = "Jack's Giant", Muerte = "Muerte", Pup = "Pup the Magic Dragon",
    SadDracula = "Sad Dracula", TrophyHunter = "Trophy Hunter",
    // In the shop
    PiedPiper = "Pied Piper", Loki = "Loki", PotionMaster = "Potion Master",
    Sphinx = "The Sphinx", PeterPants = "Peter Pants", Goldilocks = "Goldilocks",
    PhoenixAngel = "Phoenix Angel", Mask = "Mask", Grandmother = "Grandmother",
    BigBadWolf = "Big Bad Wolf", PansShadow = "Pan's Shadow", Xelhua = "Xelhua",
    Skip = "Skip, the Time Skipper", Gwen = "Gwen", Rumplestiltskin = "Rumplestiltskin",
    HeadlessHorseman = "The Headless Horseman", Puffy = "Puffy",
    CursedKing = "The Cursed King", Sharebear = "Sharebear", Iggy = "Iggy",
    Zippee = "Zippee the Zombee", MorganLeFay = "Morgan le Fay", KingMidas = "King Midas",
    WonderWaddle = "Wonder Waddle", HoardDragon = "Hoard Dragon",
    SirGalahad = "Sir Galahad", Merlin = "Merlin", Mihri = "Mihri, King Lion",
    Mordred = "Mordred", MadCatter = "Mad Catter", Apocalypse = "Apocalypse",
}

pub const NAME_COUNT: usize = NAMES.len() + 1;

/// Tribes and keywords are bits, in the order of catalog.py.
pub mod tribe {
    pub const ANIMAL: u32 = 1;
    pub const MONSTER: u32 = 1 << 1;
    pub const MAGE: u32 = 1 << 2;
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
    pub tribes: Option<u32>, // everyone if none
    pub attack: i64,
    pub health: i64,
}

impl Aura {
    pub fn helps(&self, tribes: u32) -> bool {
        self.tribes.is_none_or(|wanted| wanted & tribes != 0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Character,
    Spell,
    Treasure,
    Hero,
    Quest,
}

const KINDS: [Kind; 5] = [
    Kind::Character,
    Kind::Spell,
    Kind::Treasure,
    Kind::Hero,
    Kind::Quest,
];

#[derive(Clone, Debug)]
pub struct Card {
    pub kind: Kind,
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
    /// Characters that merge with each other share this.
    pub family: usize,
    /// It merges with cards by another name, and the upgraded one is of its own kind.
    pub guest: bool,
    /// Another spell can be cast after this one.
    pub again: bool,
    /// What a character upgrades to.
    pub upgrade: Option<usize>,
}

impl Card {
    /// How many times an ability counts.
    pub fn copies(&self) -> i64 {
        1 + self.golden as i64
    }

    pub fn is_quest(&self) -> bool {
        self.keywords & keyword::QUEST != 0
    }

    /// How much is left to do for a quest, at the start.
    pub fn quest(&self) -> i64 {
        match self.name {
            Name::CinderElla | Name::Nutcracker => 4,
            Name::BravePrincess => 3,
            Name::PrincessWight => 7,
            Name::Lancelot => 1,
            Name::Hercules => 100,
            _ => 0,
        }
    }

    pub fn gives_xp(&self) -> bool {
        matches!(
            self.name,
            Name::TurkishDelight | Name::WishUponAStar | Name::TheEnd
        )
    }

    /// What a character makes of a bonus.
    pub fn doubled(&self, attack: i64, health: i64) -> (i64, i64) {
        let copies = self.copies();
        match self.name {
            Name::Dubly | Name::Triply => (attack * (1 + copies), health * (1 + copies)),
            Name::BurnBeard => (attack, health + attack * copies),
            _ => (attack, health),
        }
    }
}

pub struct Cards {
    pub all: Vec<Card>,
    /// Characters by name that are not golden: some summoned ones exist in several sizes.
    plain: Vec<Vec<usize>>,
    goldens: Vec<Vec<usize>>,
    /// What chance can bring, plain and golden.
    pub pool: [Vec<usize>; 2],
    /// What a shop can offer, by kind.
    pub stock: [Vec<usize>; KINDS.len()],
    /// Those that both engines know.
    pub heroes: Vec<usize>,
    bare: [usize; NAME_COUNT],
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
            goldens: vec![],
            pool: [vec![], vec![]],
            stock: Default::default(),
            heroes: vec![],
            bare: [NOWHERE; NAME_COUNT],
            named: [NOWHERE; NAME_COUNT],
        };
        for (index, line) in text.lines().enumerate() {
            let (text, rest) = line.split_once('\t').ok_or("a line without fields")?;
            let numbers = rest
                .split('\t')
                .map(|field| field.parse::<i64>())
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| format!("line {}: {error}", index + 1))?;
            let [attack, health, level, cost, kind, golden, drawn, offered, tribes, keywords, family, guest, again, upgrade, playable, ref bonuses @ ..] =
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
            let kind = *KINDS.get(kind as usize).ok_or("an unknown kind of card")?;
            let name = NAMES
                .iter()
                .find(|(known, _)| *known == text)
                .map_or(Name::Other, |found| found.1);
            let next = same.len();
            let number = *same.entry(text).or_insert(next);
            if number == cards.plain.len() {
                cards.plain.push(vec![]);
                cards.goldens.push(vec![]);
            }
            if name != Name::Other {
                cards.named[name as usize] = number;
            }
            if kind == Kind::Character {
                let found = if golden == 0 {
                    &mut cards.plain
                } else {
                    &mut cards.goldens
                };
                found[number].push(index);
            }
            if name != Name::Other && golden == 0 && cards.bare[name as usize] == NOWHERE {
                cards.bare[name as usize] = index;
            }
            if playable != 0 {
                cards.heroes.push(index);
            }
            if offered != 0 {
                cards.stock[kind as usize].push(index);
            }
            if drawn != 0 {
                cards.pool[(golden != 0) as usize].push(index);
            }
            cards.all.push(Card {
                kind,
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
                family: family as usize,
                guest: guest != 0,
                again: again != 0,
                upgrade: (upgrade >= 0).then_some(upgrade as usize),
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

    /// Any card by its name, not upgraded.
    pub fn bare(&self, name: Name) -> usize {
        let found = self.bare[name as usize];
        assert!(found != NOWHERE, "no card called {name:?}");
        found
    }

    /// The character by this name, upgraded or not.
    pub fn character(&self, name: Name, golden: bool) -> usize {
        let known = if golden { &self.goldens } else { &self.plain };
        known[self.named[name as usize]][0]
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
