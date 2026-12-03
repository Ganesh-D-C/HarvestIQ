"""
Structured Plant Pathology Knowledge Database for HarvestIQ.

Covers all 27 canonical PlantDoc model categories across 13 crop species,
plus validated fallback builders for plant-only, inconclusive, and unsupported
inputs so that no API response or UI field ever contains null/undefined values.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

REQUIRED_GUIDE_FIELDS = (
    "canonical_id",
    "plant_name",
    "common_disease_name",
    "scientific_name",
    "symptoms",
    "possible_causes",
    "favorable_conditions",
    "recommended_treatment",
    "prevention_methods",
    "recovery_recommendations",
    "references",
)

FAVORABLE_CONDITIONS_BY_ID: Dict[str, str] = {
    "Apple_Scab_Leaf": "Cool, rainy spring weather (13–24°C) with prolonged leaf wetness and dense, unpruned canopies.",
    "Apple_leaf": "Healthy category; balanced moisture and open orchard airflow keep foliar pathogens suppressed.",
    "Apple_rust_leaf": "Warm, rainy spring periods (12–24°C) when wet cedar/juniper galls release wind-borne spores.",
    "Bell_pepper_leaf": "Healthy category; drip irrigation and dry foliage minimize bacterial and fungal infection.",
    "Bell_pepper_leaf_spot": "Warm temperatures (24–30°C), high humidity, frequent rain splash, and overhead irrigation.",
    "Blueberry_leaf": "Healthy category; well-drained acidic soil (pH 4.5–5.5) and open cane pruning support leaf health.",
    "Cherry_leaf": "Healthy category; clean orchard sanitation and good sunlight penetration reduce leaf-spot risk.",
    "Corn_Gray_leaf_spot": "Warm temperatures (22–30°C), relative humidity above 90%, heavy dew, and infected surface residue.",
    "Corn_leaf_blight": "Moderate temperatures (18–27°C), frequent heavy dew or rain, and continuous corn residue.",
    "Corn_rust_leaf": "Cool-to-mild temperatures (16–23°C), high night humidity, and prolonged leaf wetness from dew.",
    "Peach_leaf": "Healthy category; dry foliage and open-vase canopy pruning limit fungal and bacterial infection.",
    "Potato_leaf_early_blight": "Warm days (24–29°C) alternating with heavy dew/rain, especially on older or nutrient-stressed plants.",
    "Potato_leaf_late_blight": "Cool, wet, overcast or foggy weather (10–24°C) with persistent leaf wetness.",
    "Raspberry_leaf": "Healthy category; trellised canes with open airflow and soil-level irrigation keep leaves dry.",
    "Soyabean_leaf": "Healthy category; proper row spacing and crop rotation keep foliar disease pressure low.",
    "Squash_Powdery_mildew_leaf": "Warm temperatures (20–27°C), shaded dense canopies, and high humidity without heavy rain wash-off.",
    "Strawberry_leaf": "Healthy category; straw mulch and drip irrigation limit soil-borne spore splash onto foliage.",
    "Tomato_Early_blight_leaf": "Warm, humid weather (24–29°C), frequent rain or overhead watering, and nutrient stress.",
    "Tomato_Septoria_leaf_spot": "Warm, wet weather (20–25°C), prolonged leaf wetness, and splashing water from soil debris.",
    "Tomato_leaf": "Healthy category; consistent base watering and pruned lower foliage reduce foliar infection.",
    "Tomato_leaf_bacterial_spot": "Warm temperatures (24–30°C), wind-driven rain, overhead sprinklers, and handling wet plants.",
    "Tomato_leaf_late_blight": "Cool, rainy, high-humidity conditions (12–22°C) with overnight dew or mist.",
    "Tomato_leaf_mosaic_virus": "Frequent plant handling, contaminated pruning tools/hands, and infected seed or debris.",
    "Tomato_leaf_yellow_virus": "Warm, dry-to-moderate weather favouring rapid silverleaf whitefly (Bemisia tabaci) reproduction.",
    "Tomato_mold_leaf": "High relative humidity (>85%), warm greenhouse/tunnel conditions (21–24°C), and poor airflow.",
    "grape_leaf": "Healthy category; trellised open canopies and sunlight accelerate leaf drying after rain.",
    "grape_leaf_black_rot": "Warm, rainy spring and early summer weather (20–27°C) with >6 hours of continuous leaf wetness.",
}


def _entry(
    canonical_id: str,
    plant_name: str,
    common_disease_name: str,
    scientific_name: str,
    is_healthy_category: bool,
    symptoms: List[str],
    possible_causes: str,
    recommended_treatment: List[str],
    prevention_methods: List[str],
    recovery_recommendations: List[str],
    references: List[str],
) -> dict:
    """Build a canonical guide entry with backward-compatible summary keys."""
    return {
        "canonical_id": canonical_id,
        "plant_name": plant_name,
        "common_disease_name": common_disease_name,
        "scientific_name": scientific_name,
        "is_healthy_category": is_healthy_category,
        "symptoms": symptoms,
        "possible_causes": possible_causes,
        "favorable_conditions": FAVORABLE_CONDITIONS_BY_ID.get(
            canonical_id,
            "Warm, humid microclimates with prolonged leaf wetness and poor canopy airflow.",
        ),
        "recommended_treatment": recommended_treatment,
        "prevention_methods": prevention_methods,
        "recovery_recommendations": recovery_recommendations,
        "references": references,
        # Backward-compatible string aliases
        "crop": plant_name,
        "disease": common_disease_name,
        "causes": possible_causes,
        "prevention": " ".join(prevention_methods),
        "treatment": " ".join(recommended_treatment),
        "management": " ".join(recovery_recommendations),
    }


DISEASE_GUIDE: Dict[str, dict] = {
    "Apple_Scab_Leaf": _entry(
        canonical_id="Apple_Scab_Leaf",
        plant_name="Apple",
        common_disease_name="Apple Scab",
        scientific_name="Venturia inaequalis",
        is_healthy_category=False,
        symptoms=[
            "Olive-green to dark velvety or scabby lesions on upper and lower leaf surfaces.",
            "Affected leaves may curl, turn yellow, and drop prematurely.",
            "Severe infection weakens trees and can later blemish developing fruit.",
        ],
        possible_causes="Fungal infection (Venturia inaequalis) spread by overwintering spores in fallen leaf litter during cool, wet spring weather.",
        recommended_treatment=[
            "Prune and safely dispose of heavily infected leaves and twigs away from the orchard.",
            "Consult a local agricultural extension officer regarding locally approved protectant or curative fungicides timed to wet infection periods; always follow label directions.",
            "Avoid applying treatments during high heat or wind drift conditions.",
        ],
        prevention_methods=[
            "Rake and destroy or compost fallen leaves in autumn to break the overwintering spore cycle.",
            "Prune canopies annually to improve sunlight penetration and rapid leaf drying.",
            "Select scab-resistant apple cultivars when planting new trees.",
        ],
        recovery_recommendations=[
            "Keep trees well watered at the root zone without wetting foliage.",
            "Maintain balanced fertilization to support healthy secondary leaf flush.",
            "Monitor new spring growth closely after rain events for recurring olive lesions.",
        ],
        references=[
            "Cornell Cooperative Extension – Apple Scab Management Guidelines",
            "UC IPM – Apple Scab Pest Management Guidelines",
        ],
    ),
    "Apple_leaf": _entry(
        canonical_id="Apple_leaf",
        plant_name="Apple",
        common_disease_name="Healthy / General Apple Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No distinct foliar disease lesions detected by this screening category.",
            "Leaf colour and surface appear consistent with general apple foliage.",
        ],
        possible_causes="General healthy apple leaf category; no confirmed fungal, bacterial, or viral pathogen identified.",
        recommended_treatment=[
            "No chemical or biological disease treatment is recommended unless clear spots, powdery patches, or pest damage appear on closer inspection.",
        ],
        prevention_methods=[
            "Maintain balanced drip or soil-level irrigation and organic mulching around the root zone.",
            "Keep orchard floor clean of fallen leaf litter between seasons.",
            "Prune trees regularly for open airflow and sunlight.",
        ],
        recovery_recommendations=[
            "Continue routine weekly scouting on both upper and lower leaf surfaces.",
            "Check soil moisture and nutrient balance if mild yellowing develops without spots.",
        ],
        references=[
            "USDA / Extension Integrated Orchard Management Practices",
        ],
    ),
    "Apple_rust_leaf": _entry(
        canonical_id="Apple_rust_leaf",
        plant_name="Apple",
        common_disease_name="Cedar Apple Rust",
        scientific_name="Gymnosporangium juniperi-virginianae",
        is_healthy_category=False,
        symptoms=[
            "Bright yellow to orange spots on the upper surface of apple leaves.",
            "Tiny dark specks in lesion centers and raised cup-like structures on the leaf underside.",
            "Heavy infection can cause premature defoliation and reduced tree vigour.",
        ],
        possible_causes="Rust fungus (Gymnosporangium spp.) requiring both apple/crabapple and nearby cedar or juniper hosts to complete its life cycle.",
        recommended_treatment=[
            "Remove severely affected shoots if localized on young trees.",
            "Seek local extension advice on locally approved rust fungicide protection during early spring petal-fall if outbreaks recur.",
            "Follow all product label safety intervals and pollinator-protection rules.",
        ],
        prevention_methods=[
            "Plant rust-resistant apple cultivars.",
            "Where practical, remove galls from nearby eastern red cedar or juniper trees in late winter.",
            "Space and prune trees to accelerate leaf drying after spring rains.",
        ],
        recovery_recommendations=[
            "Support tree recovery with adequate soil moisture and balanced potassium/nitrogen nutrition.",
            "Inspect surrounding ornamental junipers before the next spring rain season.",
        ],
        references=[
            "APS (American Phytopathological Society) – Cedar-Apple Rust",
            "PennState Extension – Tree Fruit Rust Diseases",
        ],
    ),
    "Bell_pepper_leaf": _entry(
        canonical_id="Bell_pepper_leaf",
        plant_name="Bell Pepper",
        common_disease_name="Healthy / General Bell Pepper Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific foliar disease pattern detected by this category.",
            "Foliage appears consistent with general bell pepper leaves.",
        ],
        possible_causes="General healthy bell pepper leaf category; no confirmed disease indicated.",
        recommended_treatment=[
            "No fungicide or bactericide application is needed unless water-soaked spots, wilting, or mosaic mottling develop.",
        ],
        prevention_methods=[
            "Use clean certified seeds or disease-free transplants.",
            "Water at soil level using drip irrigation to keep leaves dry.",
            "Rotate peppers out of solanaceous beds (tomato, potato, eggplant) for 2–3 years.",
        ],
        recovery_recommendations=[
            "Continue routine scouting under leaves for aphids, thrips, or early spotting.",
            "Maintain consistent soil moisture to prevent blossom-end stress.",
        ],
        references=[
            "UC IPM – Pepper Disease & Cultural Guidelines",
        ],
    ),
    "Bell_pepper_leaf_spot": _entry(
        canonical_id="Bell_pepper_leaf_spot",
        plant_name="Bell Pepper",
        common_disease_name="Bell Pepper Leaf Spot",
        scientific_name="Xanthomonas euvesicatoria / Cercospora capsici",
        is_healthy_category=False,
        symptoms=[
            "Small dark, water-soaked, or circular spots on leaves that may enlarge with yellow halos.",
            "Lesion centers may dry out, turn papery, or drop out leaving shot-holes.",
            "Severely spotted leaves turn yellow and drop prematurely.",
        ],
        possible_causes="Often associated with bacterial leaf spot (Xanthomonas spp.) or Cercospora frog-eye leaf spot spread by rain splash and contaminated seed.",
        recommended_treatment=[
            "Remove and discard heavily infected lower leaves without touching healthy wet plants.",
            "Confirm whether the causal agent is bacterial or fungal with a local agronomist before selecting a locally approved copper bactericide or targeted fungicide; always follow label instructions.",
            "Disinfect pruning tools and stakes between rows.",
        ],
        prevention_methods=[
            "Start with pathogen-free seed or hot-water treated seed and clean transplants.",
            "Avoid overhead sprinkler irrigation and never work in the crop when foliage is wet.",
            "Practice a 2–3 year rotation away from peppers and tomatoes.",
        ],
        recovery_recommendations=[
            "Mulch beds to minimize soil splash onto lower foliage.",
            "Remove fallen crop debris promptly at the end of harvest.",
        ],
        references=[
            "Cornell Vegetable MD Online – Bacterial Leaf Spot of Pepper",
            "UC IPM – Pepper Leaf Spot Management",
        ],
    ),
    "Blueberry_leaf": _entry(
        canonical_id="Blueberry_leaf",
        plant_name="Blueberry",
        common_disease_name="Healthy / General Blueberry Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific foliar disease is identified by this category.",
            "Leaf surface matches general blueberry foliage characteristics.",
        ],
        possible_causes="General healthy blueberry leaf category; note that nutrient chlorosis (iron deficiency from high soil pH) can mimic stress without pathogen infection.",
        recommended_treatment=[
            "No disease spray is needed unless necrotic spots, powdery growth, or scorching symptoms appear.",
        ],
        prevention_methods=[
            "Maintain acidic soil pH (4.5–5.5), good drainage, and pine-bark or sawdust mulch.",
            "Prune out old woody canes annually to encourage airflow.",
        ],
        recovery_recommendations=[
            "Test soil pH if interveinal yellowing occurs on young leaves.",
            "Avoid over-watering in heavy soils to protect shallow roots.",
        ],
        references=[
            "Oregon State / Extension Blueberry Cultural & Pest Guide",
        ],
    ),
    "Cherry_leaf": _entry(
        canonical_id="Cherry_leaf",
        plant_name="Cherry",
        common_disease_name="Healthy / General Cherry Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific cherry leaf disease is identified by this category.",
            "Foliage matches general cherry leaf appearance.",
        ],
        possible_causes="General healthy cherry leaf category; no confirmed pathogen detected.",
        recommended_treatment=[
            "No treatment required; inspect periodically for purple leaf spots or shot-hole symptoms.",
        ],
        prevention_methods=[
            "Clear fallen leaves in autumn to reduce cherry leaf spot inoculum.",
            "Prune canopies for sunlight and airflow and irrigate at root level.",
        ],
        recovery_recommendations=[
            "Continue seasonal monitoring during humid spring and summer periods.",
            "Maintain balanced orchard nutrition and mulch.",
        ],
        references=[
            "Michigan State / UC IPM – Stone Fruit Orchard Sanitation",
        ],
    ),
    "Corn_Gray_leaf_spot": _entry(
        canonical_id="Corn_Gray_leaf_spot",
        plant_name="Corn",
        common_disease_name="Gray Leaf Spot",
        scientific_name="Cercospora zeae-maydis",
        is_healthy_category=False,
        symptoms=[
            "Distinctive long, narrow, rectangular tan-to-grey lesions bounded strictly by leaf veins.",
            "Lesions begin on lower leaves and progress upward under humid weather.",
            "Extensive lesion coalescence reduces photosynthetic area during grain fill.",
        ],
        possible_causes="Fungal pathogen (Cercospora zeae-maydis) surviving in corn crop residue and favoured by warm, humid, overcast conditions.",
        recommended_treatment=[
            "Assess disease progression on ear leaf and upper canopy near tasseling/silking.",
            "Consult a local extension specialist regarding economic thresholds for locally approved foliar fungicides on susceptible hybrids; follow label timing and rates.",
        ],
        prevention_methods=[
            "Plant corn hybrids with strong genetic resistance to Gray Leaf Spot.",
            "Rotate corn with non-host crops (e.g., soybean or small grains).",
            "Manage infected surface crop residue where erosion practices permit.",
        ],
        recovery_recommendations=[
            "Avoid nitrogen or drought stress to preserve stalk strength through harvest.",
            "Prioritize harvesting heavily affected fields first to limit lodging losses.",
        ],
        references=[
            "Purdue Extension – Gray Leaf Spot of Corn",
            "Crop Protection Network – Corn Gray Leaf Spot",
        ],
    ),
    "Corn_leaf_blight": _entry(
        canonical_id="Corn_leaf_blight",
        plant_name="Corn",
        common_disease_name="Northern Corn Leaf Blight",
        scientific_name="Exserohilum turcicum (Setosphaeria turcica)",
        is_healthy_category=False,
        symptoms=[
            "Long, elliptical, cigar-shaped greyish-green to tan lesions (2.5–15 cm long).",
            "Lesions are not tightly restricted by leaf veins and may show dark spore-producing zones in humidity.",
            "Severe blighting causes premature leaf death from lower leaves upward.",
        ],
        possible_causes="Fungal infection (Exserohilum turcicum) overwintering in corn debris and spread by wind and rain splash in moderate, dewy weather.",
        recommended_treatment=[
            "Scout fields prior to tasseling to determine whether lesions are reaching the upper third of the canopy.",
            "Consult local agronomy advisors on whether a locally approved fungicide application is economically warranted; always follow product labels.",
        ],
        prevention_methods=[
            "Select locally adapted corn hybrids rated resistant to Northern Corn Leaf Blight.",
            "Practice at least a 1–2 year rotation out of continuous corn.",
            "Reduce surface residue of previously infected corn crops.",
        ],
        recovery_recommendations=[
            "Monitor stalk integrity late in the season because severe leaf loss can predispose plants to stalk rot.",
            "Schedule timely harvest in affected blocks.",
        ],
        references=[
            "Iowa State Extension – Northern Corn Leaf Blight",
            "Crop Protection Network – Corn Foliar Blights",
        ],
    ),
    "Corn_rust_leaf": _entry(
        canonical_id="Corn_rust_leaf",
        plant_name="Corn",
        common_disease_name="Common Corn Rust",
        scientific_name="Puccinia sorghi",
        is_healthy_category=False,
        symptoms=[
            "Small, raised, cinnamon-brown to reddish-orange pustules scattered on both upper and lower leaf surfaces.",
            "Pustules rupture the leaf epidermis and release powdery rust spores when rubbed.",
            "Later in the season pustules darken to black as teliospores form.",
        ],
        possible_causes="Airborne rust fungi (Puccinia sorghi / Puccinia polysora) blown northward by wind and favoured by cool-to-warm humid nights and heavy dew.",
        recommended_treatment=[
            "Field corn often tolerates mild rust without spraying; inspect sweet corn or susceptible seed fields closely.",
            "Consult a local agricultural extension officer if pustules cover significant leaf area before silking regarding locally approved fungicide options.",
        ],
        prevention_methods=[
            "Plant rust-resistant corn hybrids.",
            "Avoid very late planting in regions prone to late-season airborne rust spore arrival.",
        ],
        recovery_recommendations=[
            "Maintain balanced irrigation and nutrient availability to support ear fill.",
            "Scout adjacent late-planted blocks for secondary spread.",
        ],
        references=[
            "University of Illinois / Crop Protection Network – Common Rust of Corn",
        ],
    ),
    "Peach_leaf": _entry(
        canonical_id="Peach_leaf",
        plant_name="Peach",
        common_disease_name="Healthy / General Peach Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific peach leaf disease detected by this category.",
            "Leaf surface matches general peach foliage.",
        ],
        possible_causes="General healthy peach leaf category; no confirmed leaf curl or bacterial spot detected.",
        recommended_treatment=[
            "No treatment needed; watch early spring foliage for puckered/reddish leaf curl or shot-hole spots.",
        ],
        prevention_methods=[
            "Prune peach trees annually to maintain an open vase canopy for airflow.",
            "Clean orchard floor and avoid overhead wetting of foliage.",
        ],
        recovery_recommendations=[
            "Inspect new spring growth regularly and maintain balanced potassium/nitrogen feeding.",
        ],
        references=[
            "UC IPM – Peach Cultural & Disease Management",
        ],
    ),
    "Potato_leaf_early_blight": _entry(
        canonical_id="Potato_leaf_early_blight",
        plant_name="Potato",
        common_disease_name="Potato Early Blight",
        scientific_name="Alternaria solani",
        is_healthy_category=False,
        symptoms=[
            "Dark brown circular-to-angular leaf spots with characteristic concentric target-like rings.",
            "Lesions start on older lower leaves and often develop surrounding yellow halos.",
            "Severely affected leaves turn yellow, dry up, and drop prematurely.",
        ],
        possible_causes="Fungal pathogen (Alternaria solani) surviving in soil and plant debris, especially aggressive on older or nutrient-stressed potato plants in warm, alternating wet/dry weather.",
        recommended_treatment=[
            "Remove and dispose of heavily infected lower leaves on small plots.",
            "Consult a local agronomist regarding locally approved protectant fungicides if lesions progress rapidly up the canopy; strictly follow label directions and pre-harvest intervals.",
        ],
        prevention_methods=[
            "Rotate potatoes with non-solanaceous crops for 2–3 years.",
            "Maintain adequate nitrogen and potassium fertility to avoid premature plant stress.",
            "Irrigate at soil level early in the day rather than overhead.",
        ],
        recovery_recommendations=[
            "Ensure tubers mature with healthy skin set before harvest to prevent storage rot.",
            "Destroy infected haulms/vines after harvest.",
        ],
        references=[
            "NDSU Extension – Early Blight in Potato",
            "UC IPM – Potato Early Blight",
        ],
    ),
    "Potato_leaf_late_blight": _entry(
        canonical_id="Potato_leaf_late_blight",
        plant_name="Potato",
        common_disease_name="Potato Late Blight",
        scientific_name="Phytophthora infestans",
        is_healthy_category=False,
        symptoms=[
            "Irregular pale-green to dark water-soaked patches that expand rapidly across leaves and stems.",
            "White cottony or downy spore growth often visible on the leaf underside in cool, humid weather.",
            "Foliage can collapse quickly with a characteristic musty odour, risking tuber rot.",
        ],
        possible_causes="Oomycete pathogen (Phytophthora infestans) spreading rapidly via wind-borne sporangia during cool (10–24°C), wet, foggy, or rainy periods.",
        recommended_treatment=[
            "Bag and safely remove or destroy isolated infected plants immediately to halt field-wide spread (do not compost).",
            "Contact a local agricultural extension officer urgently for locally approved late-blight fungicide programs; strictly adhere to label instructions.",
        ],
        prevention_methods=[
            "Plant certified disease-free seed tubers and destroy volunteer potatoes and cull piles.",
            "Ensure well-drained hills/ridges so spores do not wash down onto developing tubers.",
            "Avoid overhead irrigation during cool humid evenings.",
        ],
        recovery_recommendations=[
            "Hill soil well over tubers and kill vines at least 2 weeks before harvest if blight is active.",
            "Inspect harvested tubers carefully and store only sound, dry potatoes.",
        ],
        references=[
            "Cornell / USAblight – Potato Late Blight Management",
            "CIP (International Potato Center) – Late Blight Field Guide",
        ],
    ),
    "Raspberry_leaf": _entry(
        canonical_id="Raspberry_leaf",
        plant_name="Raspberry",
        common_disease_name="Healthy / General Raspberry Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific raspberry foliar disease detected by this category.",
            "Leaf appearance matches general raspberry foliage.",
        ],
        possible_causes="General healthy raspberry leaf category; no confirmed rust or mosaic virus indicated.",
        recommended_treatment=[
            "No disease treatment needed unless orange rust pustules, cane lesions, or mosaic mottling develop.",
        ],
        prevention_methods=[
            "Trellis canes cleanly, remove spent fruiting canes after harvest, and control weeds for airflow.",
            "Use drip irrigation instead of overhead sprinklers.",
        ],
        recovery_recommendations=[
            "Continue routine inspection of primocanes and leaf undersides.",
        ],
        references=[
            "Pacific Northwest Pest Management Handbooks – Raspberry",
        ],
    ),
    "Soyabean_leaf": _entry(
        canonical_id="Soyabean_leaf",
        plant_name="Soybean",
        common_disease_name="Healthy / General Soybean Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific soybean disease is identified by this category.",
            "Foliage matches general soybean leaf characteristics.",
        ],
        possible_causes="General healthy soybean leaf category; no confirmed rust, frogeye leaf spot, or blight identified.",
        recommended_treatment=[
            "No fungicide or chemical intervention needed unless tan/brown pustules, frogeye spots, or wilting appear.",
        ],
        prevention_methods=[
            "Rotate soybean with corn or cereals and plant certified seed.",
            "Maintain proper row spacing and balanced soil fertility.",
        ],
        recovery_recommendations=[
            "Continue scouting pods and lower canopy during humid reproductive stages.",
        ],
        references=[
            "Crop Protection Network – Soybean Scouting Guide",
        ],
    ),
    "Squash_Powdery_mildew_leaf": _entry(
        canonical_id="Squash_Powdery_mildew_leaf",
        plant_name="Squash",
        common_disease_name="Squash Powdery Mildew",
        scientific_name="Podosphaera xanthii / Erysiphe cichoracearum",
        is_healthy_category=False,
        symptoms=[
            "White, talcum-powder-like fungal patches on upper and/or lower leaf surfaces and petioles.",
            "Infected leaves gradually turn yellow, brown, and dry prematurely.",
            "Reduced canopy shade can expose developing squash fruit to sunscald.",
        ],
        possible_causes="Powdery mildew fungi thriving in shaded, dense canopies with high relative humidity and dry-to-moderate leaf conditions.",
        recommended_treatment=[
            "Prune off the oldest, most heavily coated lower leaves and dispose of them away from the garden.",
            "Consult a local extension advisor regarding locally approved sulfur, potassium bicarbonate, horticultural oil, or bio-fungicide sprays; test on a few leaves first and follow label temperature warnings.",
        ],
        prevention_methods=[
            "Plant powdery-mildew-resistant squash cultivars.",
            "Space plants generously for full sun and breeze, and avoid excessive nitrogen fertilization.",
        ],
        recovery_recommendations=[
            "Water consistently at the soil line to reduce plant stress and support new vine growth.",
            "Remove crop residue after harvest.",
        ],
        references=[
            "Cornell Vegetable MD Online – Cucurbit Powdery Mildew",
            "UC IPM – Cucurbit Powdery Mildew",
        ],
    ),
    "Strawberry_leaf": _entry(
        canonical_id="Strawberry_leaf",
        plant_name="Strawberry",
        common_disease_name="Healthy / General Strawberry Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific strawberry leaf disease detected by this category.",
            "Foliage matches general strawberry leaf appearance.",
        ],
        possible_causes="General healthy strawberry leaf category; no confirmed leaf scorch or purple leaf spot indicated.",
        recommended_treatment=[
            "No disease treatment needed; remove older senescent leaves during routine bed cleanup.",
        ],
        prevention_methods=[
            "Use clean straw or plastic mulch to prevent soil splash onto leaves and berries.",
            "Use drip irrigation and renovate beds properly after harvest.",
        ],
        recovery_recommendations=[
            "Keep beds weed-free and scout for spider mites or early leaf spots.",
        ],
        references=[
            "UC IPM – Strawberry Pest Management Guidelines",
        ],
    ),
    "Tomato_Early_blight_leaf": _entry(
        canonical_id="Tomato_Early_blight_leaf",
        plant_name="Tomato",
        common_disease_name="Tomato Early Blight",
        scientific_name="Alternaria linariae (Alternaria solani)",
        is_healthy_category=False,
        symptoms=[
            "Brown-to-black circular leaf spots containing concentric target-like rings.",
            "Yellowing halo surrounding lesions, typically starting on older lower leaves.",
            "Gradual defoliation progressing upward if unchecked.",
        ],
        possible_causes="Fungal infection (Alternaria spp.) surviving in soil debris and splashed onto lower tomato leaves by rain or overhead watering during warm, humid weather.",
        recommended_treatment=[
            "Prune and discard heavily infected lower leaves cleanly (dispose in trash, not home compost).",
            "Avoid overhead irrigation and improve airflow around staked plants.",
            "Consult local agricultural extension guidance for locally approved protectant fungicides when disease spreads rapidly; follow label directions.",
        ],
        prevention_methods=[
            "Use healthy disease-free transplants and rotate away from tomatoes/potatoes for 2–3 years.",
            "Stake or cage plants and apply organic/plastic mulch to block soil splash.",
            "Water early in the day at the base of plants.",
        ],
        recovery_recommendations=[
            "Maintain steady soil moisture and balanced potassium/calcium nutrition.",
            "Sanitize pruning shears and stakes between seasons.",
        ],
        references=[
            "Cornell Vegetable MD Online – Early Blight of Tomato",
            "UC IPM – Tomato Early Blight",
        ],
    ),
    "Tomato_Septoria_leaf_spot": _entry(
        canonical_id="Tomato_Septoria_leaf_spot",
        plant_name="Tomato",
        common_disease_name="Tomato Septoria Leaf Spot",
        scientific_name="Septoria lycopersici",
        is_healthy_category=False,
        symptoms=[
            "Numerous small circular spots (2–5 mm) with dark brown borders and pale tan or grey centers.",
            "Tiny black pimple-like fruiting bodies (pycnidia) often visible in spot centers under magnification.",
            "Infected lower leaves turn yellow, wither, and drop off rapidly.",
        ],
        possible_causes="Fungal pathogen (Septoria lycopersici) overwintering on tomato debris and solanaceous weeds, spread upward by splashing water and wet handling.",
        recommended_treatment=[
            "Remove infected lower leaves and keep remaining foliage dry.",
            "Sanitize stakes, cages, and hands after pruning affected plants.",
            "Consult local extension recommendations for locally approved protectant fungicides if infection threatens upper fruiting foliage; follow label instructions.",
        ],
        prevention_methods=[
            "Mulch soil heavily beneath tomato plants and use drip or soil-level watering.",
            "Remove nightshade weeds (e.g., horsenettle) and rotate crops for 2–3 years.",
            "Space plants widely and stake for maximum airflow.",
        ],
        recovery_recommendations=[
            "Avoid working among plants when leaves are wet from rain or dew.",
            "Clear all tomato vines and debris thoroughly after harvest.",
        ],
        references=[
            "Missouri Botanical Garden / Cornell Extension – Septoria Leaf Spot of Tomato",
        ],
    ),
    "Tomato_leaf": _entry(
        canonical_id="Tomato_leaf",
        plant_name="Tomato",
        common_disease_name="Healthy / General Tomato Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific foliar disease pattern detected by this category.",
            "Foliage matches general tomato leaf appearance.",
        ],
        possible_causes="General healthy tomato leaf category; no confirmed fungal, bacterial, or viral lesion identified.",
        recommended_treatment=[
            "No disease spray needed; continue weekly inspection of lower leaves and stem undersides.",
        ],
        prevention_methods=[
            "Water consistently at the soil base, mulch beds, and prune lower suckers for airflow.",
            "Maintain balanced calcium and potassium nutrition.",
        ],
        recovery_recommendations=[
            "Monitor regularly for whiteflies, aphids, or early spotting after rain.",
        ],
        references=[
            "UC IPM – Tomato Integrated Pest Management",
        ],
    ),
    "Tomato_leaf_bacterial_spot": _entry(
        canonical_id="Tomato_leaf_bacterial_spot",
        plant_name="Tomato",
        common_disease_name="Tomato Bacterial Spot",
        scientific_name="Xanthomonas perforans / Xanthomonas vesicatoria",
        is_healthy_category=False,
        symptoms=[
            "Small, dark, water-soaked spots on leaves that turn brownish-black and may appear greasy.",
            "Spots often coalesce into blighted areas, causing leaves to yellow and drop.",
            "Raised scabby spots can also appear on green tomato fruit.",
        ],
        possible_causes="Bacterial pathogen (Xanthomonas spp.) introduced on contaminated seed/transplants and spread rapidly by wind-driven rain, overhead irrigation, and handling wet foliage.",
        recommended_treatment=[
            "Remove severely infected plants or lower foliage and avoid handling healthy plants afterward.",
            "Disinfect tools and stakes carefully.",
            "Consult a local extension specialist regarding locally approved copper-based or biological bactericide programs; always follow product labels.",
        ],
        prevention_methods=[
            "Use certified pathogen-free seed and inspect transplants closely before planting.",
            "Eliminate overhead watering and never prune or tie wet plants.",
            "Rotate out of tomatoes and peppers for at least 2–3 years.",
        ],
        recovery_recommendations=[
            "Mulch beds to curb soil splash and control solanaceous volunteer weeds.",
            "Remove all crop residue completely at season end.",
        ],
        references=[
            "UF/IFAS Extension – Bacterial Spot of Tomato",
            "UC IPM – Tomato Bacterial Spot",
        ],
    ),
    "Tomato_leaf_late_blight": _entry(
        canonical_id="Tomato_leaf_late_blight",
        plant_name="Tomato",
        common_disease_name="Tomato Late Blight",
        scientific_name="Phytophthora infestans",
        is_healthy_category=False,
        symptoms=[
            "Large, irregular pale-green to dark water-soaked blotches on leaves and dark brown stem lesions.",
            "White fuzzy mould-like growth often appears on leaf undersides during cool, humid weather.",
            "Rapid collapse of foliage and firm dark-brown fruit rot.",
        ],
        possible_causes="Oomycete pathogen (Phytophthora infestans) spread via airborne spores over long distances during cool, wet weather.",
        recommended_treatment=[
            "Immediately bag and remove infected plant material away from the garden/field (do not compost).",
            "Contact a local agricultural officer promptly regarding locally approved late-blight fungicides to protect nearby healthy plants; follow label instructions.",
        ],
        prevention_methods=[
            "Plant late-blight-tolerant tomato varieties and source healthy transplants.",
            "Space plants generously, avoid overhead irrigation, and inspect nearby potato crops.",
        ],
        recovery_recommendations=[
            "Destroy severely blighted plants early to protect neighbouring fields.",
            "Avoid saving seed or replanting in infected residue.",
        ],
        references=[
            "Cornell Vegetable MD Online – Late Blight of Tomato",
            "USAblight – Tomato & Potato Late Blight",
        ],
    ),
    "Tomato_leaf_mosaic_virus": _entry(
        canonical_id="Tomato_leaf_mosaic_virus",
        plant_name="Tomato",
        common_disease_name="Tomato Mosaic Virus",
        scientific_name="Tomato mosaic virus (ToMV)",
        is_healthy_category=False,
        symptoms=[
            "Alternating light-green and dark-green mosaic mottling across leaflets.",
            "Narrowed, distorted, or fern-like young leaves and overall stunted plant growth.",
            "Uneven fruit ripening or internal browning in severe strains.",
        ],
        possible_causes="Highly stable viral pathogen (ToMV) transmitted mechanically via hands, clothing, pruning tools, tobacco products, and infected seed.",
        recommended_treatment=[
            "There is no chemical cure for plant viruses; carefully bag and remove confirmed infected plants to protect healthy neighbours.",
            "Wash hands thoroughly with soap/milk and disinfect pruning tools before touching healthy tomatoes.",
        ],
        prevention_methods=[
            "Grow ToMV-resistant tomato varieties and use certified virus-free seed.",
            "Avoid tobacco use around plants and sanitize greenhouse benches/tools regularly.",
        ],
        recovery_recommendations=[
            "Do not save seed from symptomatic plants and remove root debris after harvest.",
            "Rotate or sterilize greenhouse media where feasible.",
        ],
        references=[
            "UC IPM – Tobacco & Tomato Mosaic Viruses",
            "APS – Tomato Mosaic Virus",
        ],
    ),
    "Tomato_leaf_yellow_virus": _entry(
        canonical_id="Tomato_leaf_yellow_virus",
        plant_name="Tomato",
        common_disease_name="Tomato Yellow Leaf Curl Virus",
        scientific_name="Tomato yellow leaf curl virus (TYLCV)",
        is_healthy_category=False,
        symptoms=[
            "Strong upward curling/cupping and yellowing along leaf margins.",
            "Stunted, bushy upper shoot growth with noticeably smaller new leaves.",
            "Blossom drop and drastically reduced fruit set on infected plants.",
        ],
        possible_causes="Viral disease (TYLCV) transmitted persistently by silverleaf whiteflies (Bemisia tabaci), not by seed or casual touch.",
        recommended_treatment=[
            "No chemical cure exists once infected; rogue out confirmed young infected plants early in a sealed bag to stop whiteflies from spreading the virus.",
            "Consult local extension advisors for integrated whitefly vector control (yellow sticky traps, reflective mulches, or locally approved selective insecticides following labels).",
        ],
        prevention_methods=[
            "Plant TYLCV-tolerant/resistant tomato hybrids.",
            "Protect nurseries with fine insect-proof netting (50-mesh) and control solanaceous weeds.",
        ],
        recovery_recommendations=[
            "Maintain strict weed-free borders and a tomato-free break between seasons in high-pressure areas.",
            "Monitor neighbouring crops continuously for whitefly adults/nymphs.",
        ],
        references=[
            "UF/IFAS Extension – Tomato Yellow Leaf Curl Virus",
            "UC IPM – Tomato Yellow Leaf Curl",
        ],
    ),
    "Tomato_mold_leaf": _entry(
        canonical_id="Tomato_mold_leaf",
        plant_name="Tomato",
        common_disease_name="Tomato Leaf Mold",
        scientific_name="Passalora fulva (Fulvia fulva)",
        is_healthy_category=False,
        symptoms=[
            "Pale green or yellowish blotches on the upper surface of older leaves.",
            "Olive-green to velvety grey-purple spore growth directly underneath on the lower leaf surface.",
            "Leaves curl, wither, and drop prematurely under prolonged high humidity.",
        ],
        possible_causes="Fungal infection (Passalora fulva) strongly favoured by relative humidity above 85% and poor air circulation, especially in greenhouses and high tunnels.",
        recommended_treatment=[
            "Increase greenhouse ventilation, reduce relative humidity, and prune heavily affected lower leaves carefully.",
            "Consult local extension guidance for locally approved fungicide options if greenhouse outbreaks persist; follow product labels.",
        ],
        prevention_methods=[
            "Ventilate and heat/circulate air in protected structures to prevent condensation.",
            "Plant leaf-mold-resistant cultivars, space plants widely, and water at soil level early in the day.",
        ],
        recovery_recommendations=[
            "Sanitize greenhouse structures and remove all crop debris after harvest.",
            "Avoid overhead misting and excessive nitrogen feeding.",
        ],
        references=[
            "Cornell Vegetable MD Online – Tomato Leaf Mold",
            "Clemson HGIC – Tomato Leaf Mold",
        ],
    ),
    "grape_leaf": _entry(
        canonical_id="grape_leaf",
        plant_name="Grape",
        common_disease_name="Healthy / General Grape Leaf",
        scientific_name="N/A (Healthy / non-specific leaf category)",
        is_healthy_category=True,
        symptoms=[
            "No specific grapevine disease detected by this category.",
            "Leaf surface matches general grape foliage.",
        ],
        possible_causes="General healthy grape leaf category; no confirmed black rot or mildew lesions identified.",
        recommended_treatment=[
            "No treatment required; continue routine vineyard canopy scouting.",
        ],
        prevention_methods=[
            "Train vines on trellises for sun exposure and airflow, and clear fallen leaves.",
            "Water at root level and manage shoot thinning.",
        ],
        recovery_recommendations=[
            "Monitor undersides of leaves after humid rains for downy mildew or black rot spots.",
        ],
        references=[
            "UC IPM – Grape Pest Management Guidelines",
        ],
    ),
    "grape_leaf_black_rot": _entry(
        canonical_id="grape_leaf_black_rot",
        plant_name="Grape",
        common_disease_name="Grape Black Rot",
        scientific_name="Guignardia bidwellii (Phyllosticta ampelicida)",
        is_healthy_category=False,
        symptoms=[
            "Small circular reddish-brown leaf lesions with distinct dark brown/black margins.",
            "Tiny black dot-like fruiting bodies (pycnidia) arranged near the inside edge of spots.",
            "If unchecked, berries shrivel into hard, wrinkled black mummies.",
        ],
        possible_causes="Fungal pathogen (Guignardia bidwellii) overwintering inside mummified berries and infected canes, releasing spores during warm spring rains.",
        recommended_treatment=[
            "Remove infected leaves and shrivelled black fruit mummies from vines and ground.",
            "Consult local viticulture extension regarding locally approved protectant spray schedules from shoot growth through veraison; always follow label rules.",
        ],
        prevention_methods=[
            "Prune and destroy mummified clusters and diseased canes during winter dormancy.",
            "Open the vine canopy by leaf pulling and shoot positioning for rapid drying.",
        ],
        recovery_recommendations=[
            "Keep vineyard floor clean of dropped mummies and weeds.",
            "Scout fruit clusters closely for early sunken brown spots during warm wet spells.",
        ],
        references=[
            "Cornell / Ohio State Extension – Black Rot of Grape",
            "UC IPM – Grape Black Rot",
        ],
    ),
}

SUPPORTED_PLANTS: List[str] = sorted(
    {entry["plant_name"] for entry in DISEASE_GUIDE.values()}
)

DEFAULT_REFERENCES: List[str] = [
    "PlantDoc Benchmark Taxonomy (27 Leaf Classes across 13 Crops)",
    "UC IPM / Cornell Plant Pathology Extension Guidelines",
]


def _ensure_non_empty_list(value, fallback: List[str]) -> List[str]:
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if item is not None and str(item).strip()]
        if cleaned:
            return cleaned
    elif isinstance(value, str) and value.strip():
        return [value.strip()]
    return list(fallback)


def normalize_guide_entry(info: dict) -> dict:
    """Guarantee every guide field is populated with non-null, non-empty values."""
    plant_name = str(info.get("plant_name") or info.get("crop") or "Not identified").strip()
    disease_name = str(
        info.get("common_disease_name") or info.get("disease") or "Diagnostic category unavailable"
    ).strip()
    scientific_name = str(info.get("scientific_name") or "Not applicable").strip()
    possible_causes = (
        str(
            info.get("possible_causes")
            or info.get("causes")
            or "Cause cannot be determined without a clear, supported leaf image."
        ).strip()
    )
    favorable_conditions = str(
        info.get("favorable_conditions")
        or FAVORABLE_CONDITIONS_BY_ID.get(str(info.get("canonical_id") or "").strip())
        or "Environmental factors cannot be confirmed without a verified diagnosis; prolonged leaf wetness and poor airflow generally increase foliar disease risk."
    ).strip()

    symptoms = _ensure_non_empty_list(
        info.get("symptoms"),
        ["No confirmed disease symptoms could be verified from this image."],
    )
    recommended_treatment = _ensure_non_empty_list(
        info.get("recommended_treatment") or info.get("treatment"),
        [
            "Treatment guidance is unavailable without a confirmed diagnosis. Consult a qualified local agricultural extension specialist."
        ],
    )
    prevention_methods = _ensure_non_empty_list(
        info.get("prevention_methods") or info.get("prevention"),
        [
            "Use healthy planting material, ensure good canopy airflow, and avoid excessive leaf moisture."
        ],
    )
    recovery_recommendations = _ensure_non_empty_list(
        info.get("recovery_recommendations") or info.get("management"),
        [
            "Capture a clear, close-up photograph of a single leaf in bright natural light or consult a local agronomist."
        ],
    )
    references = _ensure_non_empty_list(info.get("references"), DEFAULT_REFERENCES)

    return {
        "canonical_id": str(info.get("canonical_id") or "unclassified").strip(),
        "plant_name": plant_name,
        "common_disease_name": disease_name,
        "scientific_name": scientific_name,
        "is_healthy_category": bool(info.get("is_healthy_category", False)),
        "symptoms": symptoms,
        "possible_causes": possible_causes,
        "favorable_conditions": favorable_conditions,
        "recommended_treatment": recommended_treatment,
        "prevention_methods": prevention_methods,
        "recovery_recommendations": recovery_recommendations,
        "references": references,
        # Legacy aliases always synchronized as non-empty strings
        "crop": plant_name,
        "disease": disease_name,
        "causes": possible_causes,
        "prevention": " ".join(prevention_methods),
        "treatment": " ".join(recommended_treatment),
        "management": " ".join(recovery_recommendations),
    }


def get_disease_info(class_name: str) -> dict:
    """Return normalized disease knowledge for a canonical model class identifier."""
    if not class_name or not isinstance(class_name, str):
        return get_unsupported_plant_info()

    info = DISEASE_GUIDE.get(class_name.strip())
    if info is None:
        return get_unsupported_plant_info(class_name)

    return normalize_guide_entry(info)


def get_plant_only_info(plant_name: str) -> dict:
    """Return safe structured guidance when the plant is identified but disease is inconclusive."""
    safe_plant = str(plant_name or "Identified crop").strip() or "Identified crop"
    return normalize_guide_entry({
        "canonical_id": f"plant_only_{safe_plant.lower().replace(' ', '_')}",
        "plant_name": safe_plant,
        "common_disease_name": "Outside Supported Disease Categories / Inconclusive",
        "scientific_name": "Not confirmed",
        "is_healthy_category": False,
        "symptoms": [
            f"The leaf resembles {safe_plant}, but specific disease lesions could not be matched confidently.",
            "This condition may fall outside the specific diseases trained for this crop, or visual signs overlap multiple disorders.",
        ],
        "possible_causes": (
            "Visual features matched the plant canopy, but disease-level certainty was insufficient "
            "(for example: mixed symptoms, nutrient stress, early-stage spots, or an unsupported disorder)."
        ),
        "recommended_treatment": [
            "Treatment information is unavailable because no specific disease was confirmed. Do not apply pesticides without verifying the cause.",
            f"Consult a local agricultural extension specialist to inspect the {safe_plant} leaf directly.",
        ],
        "prevention_methods": [
            "Avoid overhead watering so foliage dries quickly.",
            "Maintain adequate plant spacing and remove dead or decaying debris around the base.",
            "Use clean tools when pruning to avoid spreading potential pathogens.",
        ],
        "recovery_recommendations": [
            f"Take another clear, well-lit close-up photo showing a single {safe_plant} leaf flat against a plain background.",
            "Check both upper and lower leaf surfaces for pests, powdery mildew, or insect damage.",
        ],
        "references": DEFAULT_REFERENCES,
    })


def get_uncertain_disease_info() -> dict:
    """Return safe structured guidance when plant identification itself is inconclusive."""
    supported_list = ", ".join(SUPPORTED_PLANTS)
    return normalize_guide_entry({
        "canonical_id": "inconclusive",
        "plant_name": "Not confidently identified",
        "common_disease_name": "Inconclusive — Clear leaf image required",
        "scientific_name": "Not applicable",
        "is_healthy_category": False,
        "symptoms": [
            "No reliable plant species or leaf disease could be verified from this upload.",
            "Image may show an unsupported plant species, background clutter, blur, or insufficient leaf detail.",
        ],
        "possible_causes": (
            f"Either the image is unclear/non-foliage or the plant is outside the 13 currently supported crops ({supported_list})."
        ),
        "recommended_treatment": [
            "Treatment information is unavailable without a confident diagnosis. Do not apply chemical or biological treatments based on an inconclusive scan.",
            "Consult a local agricultural extension officer or plant clinic for in-person inspection.",
        ],
        "prevention_methods": [
            "Capture one symptomatic leaf in sharp focus under indirect daylight.",
            "Keep the camera steady and avoid busy soil, sky, or hand backgrounds.",
        ],
        "recovery_recommendations": [
            "Upload a clearer photograph showing the complete leaf surface.",
            f"Verify whether your crop is among the 13 supported crops: {supported_list}.",
        ],
        "references": DEFAULT_REFERENCES,
    })


def get_unsupported_plant_info(category_hint: Optional[str] = None) -> dict:
    """Return safe structured guidance for unsupported classes or external plant species."""
    supported_list = ", ".join(SUPPORTED_PLANTS)
    hint_text = (
        f"Category '{category_hint}' is not part of the verified 27-class diagnostic database."
        if category_hint
        else "This plant or disease category is outside the verified diagnostic database."
    )
    return normalize_guide_entry({
        "canonical_id": "unsupported_category",
        "plant_name": "Unsupported or Unrecognized Plant",
        "common_disease_name": "Unsupported diagnostic category",
        "scientific_name": "Not applicable",
        "is_healthy_category": False,
        "symptoms": [
            hint_text,
            "No verified symptom profile is registered for this category.",
        ],
        "possible_causes": (
            f"Current model coverage spans 27 PlantDoc categories across 13 crops ({supported_list}). "
            "Crops such as Rice, Wheat, Mango, Banana, Citrus, and Cotton require expanded training datasets before automated diagnosis."
        ),
        "recommended_treatment": [
            "Treatment information is unavailable for unsupported plant or disease categories.",
            "Seek local agricultural extension diagnosis before applying any pesticide or fungicide.",
        ],
        "prevention_methods": [
            "Use certified healthy planting material and balanced irrigation.",
            "Maintain good spacing, airflow, and field sanitation.",
        ],
        "recovery_recommendations": [
            "Submit a clear close-up photo if testing one of the 13 supported crops, or consult an agricultural specialist.",
        ],
        "references": DEFAULT_REFERENCES,
    })


def get_plant_mismatch_info(selected_plant: str, detected_plant: str = "Inconclusive") -> dict:
    """Return non-null guidance when the uploaded leaf does not match the selected plant."""
    safe_selected = str(selected_plant or "Selected plant").strip()
    safe_detected = str(detected_plant or "Inconclusive").strip()
    detected_note = (
        f" (visual features aligned closer to {safe_detected})"
        if safe_detected and safe_detected.lower() not in {"inconclusive", "unknown", safe_selected.lower()}
        else ""
    )
    return normalize_guide_entry({
        "canonical_id": f"mismatch_{safe_selected.lower().replace(' ', '_')}",
        "plant_name": safe_selected,
        "common_disease_name": "Plant Mismatch — Diagnosis Blocked",
        "scientific_name": "Not applicable (species validation failed)",
        "is_healthy_category": False,
        "symptoms": [
            f"Uploaded image did not validate as a {safe_selected} leaf{detected_note}.",
            "Disease diagnosis was halted intentionally to prevent an inaccurate cross-species prediction.",
        ],
        "possible_causes": (
            f"Either a leaf from another crop was uploaded while {safe_selected} was selected, "
            "or background clutter/blur prevented species verification."
        ),
        "recommended_treatment": [
            "Treatment information is withheld because plant species validation did not pass.",
            f"Upload a clear close-up photograph of a {safe_selected} leaf, or select the matching plant species in Step 1.",
        ],
        "prevention_methods": [
            "Ensure only one leaf fills the center of the frame against a plain background.",
            "Capture photos in bright indirect daylight without motion blur.",
        ],
        "recovery_recommendations": [
            f"Verify your selected species ({safe_selected}) matches the photographed crop and retry.",
        ],
        "references": DEFAULT_REFERENCES,
    })


def get_species_model_pending_info(species_name: str, recommended_datasets: Optional[List[str]] = None) -> dict:
    """Return honest coverage guidance for candidate species awaiting trained models."""
    safe_name = str(species_name or "Selected plant").strip()
    datasets_str = ", ".join(recommended_datasets or ["crop-specific public plant pathology datasets"])
    return normalize_guide_entry({
        "canonical_id": f"unsupported_species_{safe_name.lower().replace(' ', '_')}",
        "plant_name": safe_name,
        "common_disease_name": f"Disease Model Not Yet Available for {safe_name}",
        "scientific_name": "Not applicable (model training pending)",
        "is_healthy_category": False,
        "symptoms": [
            f"Automated disease classification for {safe_name} is not yet trained in this deployment.",
            "No unrelated classifier was run on your image to avoid generating a false diagnosis.",
        ],
        "possible_causes": (
            f"The live MobileNetV2 model currently covers 27 PlantDoc categories across 13 species. "
            f"Adding {safe_name} requires training and independent validation on dedicated datasets ({datasets_str})."
        ),
        "recommended_treatment": [
            f"Treatment information is unavailable because {safe_name} disease models are not yet trained.",
            f"Consult a local agricultural extension specialist or plant clinic for {safe_name} diagnosis.",
        ],
        "prevention_methods": [
            "Use disease-free seed or planting material and avoid overhead irrigation.",
            "Maintain proper row spacing, weed control, and field sanitation.",
        ],
        "recovery_recommendations": [
            f"Inspect {safe_name} leaves closely for expanding spots, rust pustules, wilting, or insect vectors and share clear photos with a local agronomist.",
        ],
        "references": DEFAULT_REFERENCES,
    })


def validate_disease_guide(class_names: Iterable[str]) -> dict:
    """
    Validate that every model class has a complete, non-duplicate entry in DISEASE_GUIDE.
    Returns a structured audit report.
    """
    class_list = list(class_names)
    missing_classes: List[str] = []
    incomplete_entries: Dict[str, List[str]] = {}
    seen_pairs: Dict[tuple, str] = {}
    duplicate_entries: List[dict] = []

    for cls in class_list:
        entry = DISEASE_GUIDE.get(cls)
        if entry is None:
            missing_classes.append(cls)
            continue

        bad_fields: List[str] = []
        for field in REQUIRED_GUIDE_FIELDS:
            val = entry.get(field)
            if val is None:
                bad_fields.append(field)
            elif isinstance(val, str) and not val.strip():
                bad_fields.append(field)
            elif isinstance(val, list) and len(val) == 0:
                bad_fields.append(field)

        if entry.get("canonical_id") != cls:
            bad_fields.append("canonical_id_mismatch")

        if bad_fields:
            incomplete_entries[cls] = bad_fields

        pair = (
            str(entry.get("plant_name", "")).strip().lower(),
            str(entry.get("common_disease_name", "")).strip().lower(),
        )
        if pair in seen_pairs:
            duplicate_entries.append({
                "first": seen_pairs[pair],
                "duplicate": cls,
                "pair": pair,
            })
        else:
            seen_pairs[pair] = cls

    extra_entries = sorted(set(DISEASE_GUIDE.keys()) - set(class_list))

    return {
        "valid": not missing_classes and not incomplete_entries and not duplicate_entries,
        "total_classes": len(class_list),
        "covered_classes": len(class_list) - len(missing_classes),
        "missing_classes": missing_classes,
        "incomplete_entries": incomplete_entries,
        "duplicate_entries": duplicate_entries,
        "extra_entries": extra_entries,
    }


if __name__ == "__main__":
    import json
    from pathlib import Path

    class_file = Path(__file__).resolve().parent.parent / "models" / "disease_weighted" / "class_names.json"
    names = json.loads(class_file.read_text(encoding="utf-8")) if class_file.exists() else list(DISEASE_GUIDE.keys())
    report = validate_disease_guide(names)
    print("HarvestIQ Disease Knowledge Database Audit")
    print(json.dumps(report, indent=2))
