"""Small deterministic concept dataset for SNMF activation decomposition.

The paper generated concept sentences with proprietary LLM calls. This module
keeps the same train/evaluate procedure but uses fixed, agent-authored English
sentences so compute jobs need no internet or paid APIs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConceptSplit:
    train: list[str]
    eval: list[str]


CONCEPTS: dict[str, ConceptSplit] = {
    "monday": ConceptSplit(
        train=[
            "Monday morning opened with a planning meeting and fresh weekly goals.",
            "The bakery posts its new bread schedule every Monday before sunrise.",
            "On Monday the students reviewed homework and prepared for lectures.",
            "She always waters the office plants on Monday after lunch.",
            "The train timetable changes every Monday during the winter season.",
            "Monday brought a quiet inbox and a long list of tasks.",
            "Our team reserves Monday afternoon for reports and budget updates.",
            "The museum closes early on Monday for routine maintenance.",
            "He starts each Monday by writing priorities in a blue notebook.",
            "Monday practice focused on passing drills and defensive movement.",
        ],
        eval=[
            "Monday evening was set aside for laundry and meal preparation.",
            "The clinic accepts walk-in appointments every Monday morning.",
            "On Monday the orchestra rehearsed the opening movement twice.",
            "The newsletter is drafted on Monday and published on Tuesday.",
            "Monday traffic slowed near the bridge after the first snowfall.",
        ],
    ),
    "tuesday": ConceptSplit(
        train=[
            "Tuesday afternoon included a science lab and a short quiz.",
            "The cafe introduces a different soup every Tuesday at noon.",
            "On Tuesday the committee reviews proposals from local artists.",
            "Tuesday practice began with stretches and a review of formations.",
            "The library hosts chess lessons for children on Tuesday evenings.",
            "She files invoices every Tuesday before the accounting call.",
            "Tuesday storms delayed the ferry but cleared before sunset.",
            "The gardener trims the roses on Tuesday during spring.",
            "A new puzzle appears in the newspaper each Tuesday.",
            "Tuesday lectures covered migration, maps, and coastal climates.",
        ],
        eval=[
            "Tuesday breakfast featured oatmeal, pears, and strong coffee.",
            "The repair shop returns completed bicycles on Tuesday afternoon.",
            "On Tuesday the choir practiced harmonies in the chapel.",
            "The mayor gives office hours every Tuesday near city hall.",
            "Tuesday shipments arrived with labels sorted by neighborhood.",
        ],
    ),
    "wednesday": ConceptSplit(
        train=[
            "Wednesday classes ended early because the auditorium needed cleaning.",
            "The radio station broadcasts local interviews every Wednesday night.",
            "On Wednesday the hikers crossed the ridge before the fog arrived.",
            "Wednesday lunch was served in the courtyard under striped umbrellas.",
            "The archive opens rare manuscript rooms on Wednesday mornings.",
            "She schedules piano lessons for Wednesday after school.",
            "Wednesday market stalls sold herbs, apples, and handmade baskets.",
            "The design review happens every Wednesday in the west conference room.",
            "Wednesday rain filled the barrels beside the greenhouse.",
            "He sends progress notes each Wednesday to the entire project team.",
        ],
        eval=[
            "Wednesday dinner was a simple stew with warm bread.",
            "The theater discounts balcony seats on Wednesday evenings.",
            "On Wednesday the botanist cataloged seedlings in the nursery.",
            "Wednesday meetings often include maps of the construction site.",
            "The ferry crew practices emergency drills every Wednesday.",
        ],
    ),
    "thursday": ConceptSplit(
        train=[
            "Thursday brought a guest lecture about fossils and ancient rivers.",
            "The grocery delivery arrives every Thursday before the dinner rush.",
            "On Thursday the editors choose photographs for the weekend issue.",
            "Thursday rehearsals are reserved for costumes and stage lighting.",
            "The workshop teaches basic carpentry on Thursday nights.",
            "She checks the weather instruments every Thursday at noon.",
            "Thursday volunteers packed blankets for the shelter downtown.",
            "The debate club meets Thursday in the old history classroom.",
            "Thursday fog softened the harbor lights and quiet streets.",
            "He updates the inventory spreadsheet every Thursday morning.",
        ],
        eval=[
            "Thursday tea was served with lemon biscuits and marmalade.",
            "The gallery opens a new exhibit every Thursday evening.",
            "On Thursday the dentist reviewed x-rays with three patients.",
            "Thursday training emphasized balance, footwork, and careful timing.",
            "The warehouse counts replacement parts every Thursday.",
        ],
    ),
    "friday": ConceptSplit(
        train=[
            "Friday evening filled the plaza with music and crowded restaurants.",
            "The office celebrates completed projects every Friday afternoon.",
            "On Friday the students submitted essays before the final bell.",
            "Friday practice ended early so families could travel.",
            "The bakery sells cinnamon rolls every Friday before noon.",
            "She writes thank-you notes each Friday after closing the shop.",
            "Friday sunlight flashed across the windows of the train station.",
            "The film club screens documentaries on Friday nights.",
            "Friday reports summarize sales, repairs, and customer requests.",
            "He cleans his desk every Friday before leaving work.",
        ],
        eval=[
            "Friday lunch included roasted vegetables and a slice of pie.",
            "The school band performs in the courtyard every Friday.",
            "On Friday the florist arranged lilies for weekend weddings.",
            "Friday traffic moved slowly toward the stadium.",
            "The manager signs payroll forms each Friday morning.",
        ],
    ),
    "saturday": ConceptSplit(
        train=[
            "Saturday morning started with pancakes and a walk through the park.",
            "The farmers market fills the square every Saturday before noon.",
            "On Saturday the family repaired the fence behind the garden.",
            "Saturday games brought bright jerseys and loud cheering.",
            "The community pool offers swimming lessons on Saturday afternoons.",
            "She visits the bookshop every Saturday after breakfast.",
            "Saturday concerts attract visitors from nearby towns.",
            "The hiking club meets Saturday at the trailhead by the lake.",
            "Saturday clouds cleared just before the outdoor wedding.",
            "He bakes sourdough every Saturday in a cast iron pot.",
        ],
        eval=[
            "Saturday brunch lasted until the rain stopped.",
            "The museum runs craft sessions for children every Saturday.",
            "On Saturday the cyclists followed a route along the canal.",
            "Saturday fireworks reflected across the harbor.",
            "The carpenter teaches a workshop each Saturday morning.",
        ],
    ),
    "sunday": ConceptSplit(
        train=[
            "Sunday afternoon was quiet, with newspapers spread across the table.",
            "The choir sings at the stone church every Sunday morning.",
            "On Sunday the family cooked soup and called distant relatives.",
            "Sunday walks often end at the pond near the library.",
            "The train station feels unusually calm on Sunday evenings.",
            "She reads long novels every Sunday beside the window.",
            "Sunday dinner included pasta, salad, and baked apples.",
            "The bakery closes on Sunday after selling the last baguettes.",
            "Sunday sunlight warmed the porch and the empty street.",
            "He prepares lesson plans every Sunday for the coming week.",
        ],
        eval=[
            "Sunday breakfast was slow and full of conversation.",
            "The cathedral bells ring every Sunday at noon.",
            "On Sunday the gardener rested beside the tomato vines.",
            "Sunday letters were stacked neatly on the kitchen counter.",
            "The ferry runs a shorter schedule on Sunday evenings.",
        ],
    ),
    "programming": ConceptSplit(
        train=[
            "The programmer debugged a Python function that parsed nested lists.",
            "JavaScript code updated the web page after each button click.",
            "The repository contained tests, modules, and a command line script.",
            "She refactored the database query and fixed the failing unit test.",
            "A compiler warning pointed to an unused variable in the loop.",
            "The engineer reviewed pull requests and merged the feature branch.",
            "The API returned JSON after the server validated the request.",
            "He wrote a recursive algorithm to traverse the syntax tree.",
            "The notebook compared runtime for several matrix operations.",
            "A shell script installed dependencies and launched the service.",
        ],
        eval=[
            "The developer patched a bug in the authentication middleware.",
            "TypeScript annotations made the function signature easier to read.",
            "The test suite failed after a change to the sorting algorithm.",
            "She deployed the backend service after reviewing the logs.",
            "The parser rejected invalid tokens in the source file.",
        ],
    ),
    "cooking": ConceptSplit(
        train=[
            "The chef simmered onions, garlic, and tomatoes in a heavy pan.",
            "She whisked eggs with herbs before pouring them into the skillet.",
            "The recipe called for roasted peppers and a spoonful of olive oil.",
            "He kneaded the dough until it became smooth and elastic.",
            "The soup tasted richer after adding stock and fresh thyme.",
            "A sharp knife sliced carrots, celery, and potatoes for the stew.",
            "The kitchen smelled of toasted cumin and warm bread.",
            "She folded whipped cream into the chilled lemon custard.",
            "The cook seasoned the fish with salt, dill, and lemon zest.",
            "They baked the casserole until the cheese turned golden.",
        ],
        eval=[
            "The sauce thickened after the butter melted into the pan.",
            "She chopped parsley and sprinkled it over the roasted vegetables.",
            "The baker measured flour carefully before mixing the batter.",
            "He grilled mushrooms with pepper and a little vinegar.",
            "The stew rested overnight so the flavors could deepen.",
        ],
    ),
    "music": ConceptSplit(
        train=[
            "The violin carried a bright melody above the orchestra.",
            "A drummer kept steady rhythm while the bass line moved slowly.",
            "The pianist practiced scales before learning the sonata.",
            "Her song opened with soft chords and a clear vocal phrase.",
            "The concert hall echoed with brass, strings, and applause.",
            "He tuned the guitar before recording the chorus.",
            "The composer wrote harmonies for flute and cello.",
            "A jazz trio improvised over a walking bass pattern.",
            "The choir held the final note until the conductor lowered her hand.",
            "The album mixed folk lyrics with electronic percussion.",
        ],
        eval=[
            "The trumpet solo rose above the quiet piano accompaniment.",
            "She rehearsed the aria until every phrase sounded balanced.",
            "The band changed tempo during the final chorus.",
            "A cello melody opened the second movement.",
            "The studio recorded drums, vocals, and acoustic guitar.",
        ],
    ),
}


def all_concepts() -> list[str]:
    return sorted(CONCEPTS)


def records(split: str) -> list[dict[str, str]]:
    if split not in {"train", "eval"}:
        raise ValueError(f"unknown split: {split}")
    out: list[dict[str, str]] = []
    for label in all_concepts():
        for text in getattr(CONCEPTS[label], split):
            out.append({"label": label, "text": text})
    return out


def neutral_records(excluded_label: str) -> list[dict[str, str]]:
    return [row for row in records("eval") if row["label"] != excluded_label]
