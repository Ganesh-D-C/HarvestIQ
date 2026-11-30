"""Knowledge base of agricultural guidance for the 27 PlantDoc categories."""

DISEASE_GUIDE = {
    "Apple_Scab_Leaf": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "symptoms": "Olive-green to dark, scabby spots on leaves; leaves may yellow and fall.",
        "causes": "Fungal infection (Venturia inaequalis) favoured by wet leaves and humid weather.",
        "prevention": "Prune trees for better canopy airflow, remove fallen leaf litter in autumn, and choose scab-resistant apple cultivars.",
        "treatment": "Remove heavily infected leaves and consult a local agronomist regarding approved protectant or curative fungicides timed to wet periods.",
        "management": "Remove fallen infected leaves, improve airflow and avoid overhead watering."
    },
    "Apple_leaf": {
        "crop": "Apple",
        "disease": "Apple Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "This is a general leaf category, not a confirmed disease.",
        "prevention": "Maintain balanced irrigation, mulching, and regular orchard sanitation.",
        "treatment": "No chemical treatment needed unless clear lesions or pest damage appear during inspection.",
        "management": "Monitor the plant, maintain balanced watering and inspect for unusual spots or yellowing."
    },
    "Apple_rust_leaf": {
        "crop": "Apple",
        "disease": "Apple Rust",
        "symptoms": "Orange or yellow spots on the upper leaf surface; sometimes raised structures underneath.",
        "causes": "Rust fungi (Gymnosporangium spp.), which often cycle between apple trees and nearby cedar/juniper hosts.",
        "prevention": "Plant rust-resistant varieties, space trees for airflow, and manage nearby alternate host plants where practical.",
        "treatment": "Prune severely affected shoots and seek local extension advice on early-season rust fungicide protection if infection is widespread.",
        "management": "Remove severely affected leaves, improve airflow and seek local advice about nearby host plants."
    },
    "Bell_pepper_leaf": {
        "crop": "Bell Pepper",
        "disease": "Bell Pepper Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Use drip irrigation, clean seed/transplants, and balanced fertilization.",
        "treatment": "No treatment required for healthy foliage; continue routine scouting.",
        "management": "Monitor leaf colour and growth. Maintain proper watering and field sanitation."
    },
    "Bell_pepper_leaf_spot": {
        "crop": "Bell Pepper",
        "disease": "Bell Pepper Leaf Spot",
        "symptoms": "Small dark or water-soaked spots that may enlarge and develop yellow edges.",
        "causes": "May be associated with bacterial leaf spot (Xanthomonas) or fungal pathogens spread by splashing water.",
        "prevention": "Use disease-free seeds/transplants, rotate out of peppers/tomatoes for 2–3 years, and avoid working in wet fields.",
        "treatment": "Remove affected leaves, disinfect pruning tools, and confirm whether the spot is bacterial or fungal before applying copper or targeted treatments.",
        "management": "Remove affected leaves, avoid wetting foliage and disinfect tools. Confirm the pathogen before treatment."
    },
    "Blueberry_leaf": {
        "crop": "Blueberry",
        "disease": "Blueberry Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Maintain acidic soil pH (4.5–5.5), well-drained beds, and organic mulch.",
        "treatment": "No disease treatment required unless spotting, scorching, or curling symptoms develop.",
        "management": "Monitor the plant and maintain suitable soil moisture, drainage and growing conditions."
    },
    "Cherry_leaf": {
        "crop": "Cherry",
        "disease": "Cherry Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Keep orchard floor clear of fallen leaves and prune for light penetration and airflow.",
        "treatment": "No treatment needed; continue monitoring for shot-hole spots or premature yellowing.",
        "management": "Monitor for leaf spots, yellowing and premature leaf drop."
    },
    "Corn_Gray_leaf_spot": {
        "crop": "Corn",
        "disease": "Gray Leaf Spot",
        "symptoms": "Long rectangular grey or tan lesions running parallel to leaf veins.",
        "causes": "Fungal infection (Cercospora zeae-maydis) favoured by warm, humid conditions and infected crop residue.",
        "prevention": "Rotate corn with non-host crops, manage residue through tillage where suitable, and plant resistant hybrids.",
        "treatment": "Consult a local extension specialist about fungicide timing if lesions reach upper leaves near tasseling on susceptible hybrids.",
        "management": "Use crop rotation, manage infected residue and grow suitable resistant varieties where available."
    },
    "Corn_leaf_blight": {
        "crop": "Corn",
        "disease": "Corn Leaf Blight",
        "symptoms": "Elongated tan or brown cigar-shaped lesions on corn leaves.",
        "causes": "Caused by leaf-blighting fungi (such as Exserohilum turcicum) favoured by moderate temperatures and heavy dew.",
        "prevention": "Choose resistant corn hybrids, practice crop rotation, and reduce surface infected residue.",
        "treatment": "Monitor upper canopy spread; seek local agronomy guidance on foliar fungicide thresholds for high-value or seed crops.",
        "management": "Remove or manage infected residue, rotate crops and use locally recommended resistant varieties."
    },
    "Corn_rust_leaf": {
        "crop": "Corn",
        "disease": "Corn Rust",
        "symptoms": "Small raised reddish-brown or orange pustules scattered on leaves.",
        "causes": "Rust fungi (Puccinia sorghi / Puccinia polysora) spread by wind-borne spores.",
        "prevention": "Plant rust-resistant corn hybrids and avoid late planting in high-risk humid areas.",
        "treatment": "Usually managed by host resistance; consult local extension advisors if severe pustules appear before silking.",
        "management": "Monitor crop development, use resistant varieties and seek local agricultural advice if infection increases."
    },
    "Peach_leaf": {
        "crop": "Peach",
        "disease": "Peach Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Prune annually for open canopy airflow and maintain clean orchard hygiene.",
        "treatment": "No treatment required; scout early in spring for leaf curl or bacterial spot.",
        "management": "Monitor new growth and inspect for curling, spots or unusual colour changes."
    },
    "Potato_leaf_early_blight": {
        "crop": "Potato",
        "disease": "Potato Early Blight",
        "symptoms": "Brown circular spots with concentric target-like rings, often surrounded by yellow halos on older leaves.",
        "causes": "Fungal infection (Alternaria solani) commonly favoured by warm conditions, rain splash, and nutrient-stressed plants.",
        "prevention": "Rotate away from solanaceous crops, maintain adequate nitrogen/potassium nutrition, and water at soil level.",
        "treatment": "Remove badly affected lower foliage and consult local agronomy guidance on protectant fungicides if disease spreads rapidly.",
        "management": "Remove badly affected foliage, rotate crops, avoid overhead watering and maintain plant health."
    },
    "Potato_leaf_late_blight": {
        "crop": "Potato",
        "disease": "Potato Late Blight",
        "symptoms": "Water-soaked dark lesions that spread quickly; white downy growth may appear underneath in humid weather.",
        "causes": "Caused by Phytophthora infestans and favoured by cool, wet conditions.",
        "prevention": "Use certified disease-free seed tubers, destroy cull piles/volunteer plants, and ensure good field drainage.",
        "treatment": "Remove or destroy infected plant material safely to prevent tuber rot and contact a local agricultural officer immediately for approved blight control.",
        "management": "Remove infected plant material safely, avoid moving infected plants through the field and seek urgent local agricultural advice."
    },
    "Raspberry_leaf": {
        "crop": "Raspberry",
        "disease": "Raspberry Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Trellis canes properly, remove spent fruiting canes, and maintain weed control.",
        "treatment": "No treatment needed unless cane spots, rust, or mosaic mottling develop.",
        "management": "Monitor leaves and maintain good airflow, drainage and field hygiene."
    },
    "Soyabean_leaf": {
        "crop": "Soybean",
        "disease": "Soybean Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Follow crop rotation, plant certified seed, and maintain proper row spacing.",
        "treatment": "No treatment needed for healthy foliage; inspect regularly for rust, frogeye leaf spot, or insect feeding.",
        "management": "Monitor for spots, yellowing and wilting. Maintain crop rotation and field sanitation."
    },
    "Squash_Powdery_mildew_leaf": {
        "crop": "Squash",
        "disease": "Squash Powdery Mildew",
        "symptoms": "White powder-like patches on upper and lower leaf surfaces; leaves may turn yellow and dry prematurely.",
        "causes": "Powdery mildew fungi favoured by high humidity, shaded canopies, and dense plant growth.",
        "prevention": "Plant mildew-resistant squash varieties, space plants widely for airflow, and avoid excessive nitrogen fertilizer.",
        "treatment": "Remove heavily affected older leaves and ask a local advisor about sulfur or potassium-bicarbonate-based control options.",
        "management": "Remove heavily affected leaves, improve spacing and airflow, and avoid excessive nitrogen."
    },
    "Strawberry_leaf": {
        "crop": "Strawberry",
        "disease": "Strawberry Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Use straw or plastic mulch to prevent soil splash and use drip irrigation.",
        "treatment": "No treatment required; remove senescent dead leaves after harvest.",
        "management": "Monitor for spots and leaf damage. Remove dead leaves and maintain good airflow."
    },
    "Tomato_Early_blight_leaf": {
        "crop": "Tomato",
        "disease": "Tomato Early Blight",
        "symptoms": "Dark brown spots with concentric rings, starting on older lower leaves.",
        "causes": "Fungal infection (Alternaria linariae / solani) favoured by warm, humid weather and soil splash.",
        "prevention": "Stake/prune tomato plants, mulch soil to stop splash, rotate crops, and water at the base.",
        "treatment": "Prune and discard infected lower leaves and consult local extension advice for appropriate protectant fungicides.",
        "management": "Remove infected lower leaves, mulch soil to reduce splash and avoid overhead watering."
    },
    "Tomato_Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease": "Tomato Septoria Leaf Spot",
        "symptoms": "Many small circular spots with pale grey centres and dark borders, often containing tiny black specks.",
        "causes": "Fungal infection (Septoria lycopersici) spread by splashing rain/irrigation and overwintering plant debris.",
        "prevention": "Avoid overhead watering, mulch under plants, remove weeds in the nightshade family, and rotate crops.",
        "treatment": "Remove infected lower leaves, sanitize stakes/cages, and seek local guidance on protectant fungicides if spreading upward.",
        "management": "Remove affected lower leaves, keep foliage dry, mulch soil and clean tools."
    },
    "Tomato_leaf": {
        "crop": "Tomato",
        "disease": "Tomato Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Maintain consistent watering, good staking, and balanced calcium/potassium nutrition.",
        "treatment": "No treatment required; continue weekly scouting under leaves for spots or pests.",
        "management": "Continue monitoring. Maintain balanced watering and inspect for spots, curling or yellowing."
    },
    "Tomato_leaf_bacterial_spot": {
        "crop": "Tomato",
        "disease": "Tomato Bacterial Spot",
        "symptoms": "Small dark, water-soaked spots on leaves that may turn necrotic and merge; leaves may yellow and drop.",
        "causes": "Bacterial infection (Xanthomonas spp.) spread through splashing water, infected seed/transplants, and handling wet plants.",
        "prevention": "Start with pathogen-free seed/transplants, avoid overhead irrigation, and never work in foliage when wet.",
        "treatment": "Remove severely affected plants/leaves, disinfect tools, and consult an agricultural advisor regarding copper-based bactericide programs.",
        "management": "Remove infected plant material, avoid handling wet plants, disinfect tools and use clean planting material."
    },
    "Tomato_leaf_late_blight": {
        "crop": "Tomato",
        "disease": "Tomato Late Blight",
        "symptoms": "Large irregular water-soaked dark patches on leaves and stems; white mould-like growth may appear underneath in humid conditions.",
        "causes": "Phytophthora infestans, an aggressive oomycete favoured by cool and wet weather.",
        "prevention": "Plant resistant varieties where available, space plants well, avoid overhead irrigation, and inspect nearby potato crops.",
        "treatment": "Promptly bag and remove infected plant material away from the field and contact local agricultural extension urgently for blight treatment.",
        "management": "Remove infected plants or plant parts safely, avoid overhead irrigation and seek prompt local agricultural advice."
    },
    "Tomato_leaf_mosaic_virus": {
        "crop": "Tomato",
        "disease": "Tomato Mosaic Virus",
        "symptoms": "Mottled light and dark green mosaic patches, distorted/fern-like leaves, and sometimes stunted growth.",
        "causes": "Viral infection (ToMV/TMV) spread mechanically through contaminated hands, tools, tobacco products, and infected seed.",
        "prevention": "Use virus-free seed/resistant cultivars and wash hands and tools with soap/disinfectant before handling plants.",
        "treatment": "There is no chemical cure for plant viruses; rogue out confirmed infected plants safely to protect healthy neighbours.",
        "management": "Remove confirmed infected plants, disinfect tools and use healthy virus-free seedlings."
    },
    "Tomato_leaf_yellow_virus": {
        "crop": "Tomato",
        "disease": "Tomato Yellow Leaf Curl Virus",
        "symptoms": "Upward curling and yellowing of leaf margins, smaller cupped leaves, and stunted plant growth with flower drop.",
        "causes": "Viral disease (TYLCV) transmitted primarily by silverleaf whiteflies (Bemisia tabaci).",
        "prevention": "Grow TYLCV-tolerant hybrids, use fine insect-proof netting in nurseries, and remove solanaceous weeds.",
        "treatment": "No direct viral cure exists; carefully remove confirmed infected plants early and implement local whitefly vector management.",
        "management": "Remove confirmed infected plants, monitor whiteflies, use suitable insect-proof nets and control weeds around the crop."
    },
    "Tomato_mold_leaf": {
        "crop": "Tomato",
        "disease": "Tomato Leaf Mold",
        "symptoms": "Pale yellow patches on upper leaf surfaces with olive-green to velvety grey mould underneath.",
        "causes": "Fungal infection (Passalora fulva) favoured by high humidity (>85%) and poor greenhouse/canopy airflow.",
        "prevention": "Ventilate greenhouses, space plants generously, prune excess suckers, and water early in the day at soil level.",
        "treatment": "Lower relative humidity, remove heavily affected lower leaves, and seek local advice if greenhouse outbreak persists.",
        "management": "Improve ventilation, avoid wetting leaves, remove infected foliage and reduce excessive humidity."
    },
    "grape_leaf": {
        "crop": "Grape",
        "disease": "Grape Leaf (possible healthy leaf)",
        "symptoms": "No specific disease is identified by this category.",
        "causes": "General leaf category; not a confirmed disease.",
        "prevention": "Train vines on trellises for sun exposure and airflow, and clear fallen leaves.",
        "treatment": "No treatment needed; monitor canopy routinely for black rot, downy mildew, or powdery mildew.",
        "management": "Monitor leaves and maintain good vineyard sanitation and airflow."
    },
    "grape_leaf_black_rot": {
        "crop": "Grape",
        "disease": "Grape Black Rot",
        "symptoms": "Reddish-brown circular leaf spots with dark borders and tiny black pimple-like fruiting bodies inside.",
        "causes": "Fungal infection (Guignardia bidwellii) surviving winter in mummified berries and infected vineyard debris.",
        "prevention": "Remove mummified fruit and infected canes during dormant pruning, and open the canopy for rapid leaf drying.",
        "treatment": "Remove infected leaves and shrivelled clusters, and consult local viticulture extension for protectant spray schedules around bloom.",
        "management": "Remove infected leaves and shrivelled fruit, improve canopy airflow and remove infected debris."
    },
}


def get_disease_info(class_name: str) -> dict:
    """Return disease information for a model prediction."""
    info = DISEASE_GUIDE.get(class_name)

    if info is None:
        return {
            "crop": "Unknown",
            "disease": "Information unavailable",
            "symptoms": "No information available for this category.",
            "causes": "Unknown",
            "prevention": "Maintain good crop hygiene, airflow, and balanced irrigation.",
            "treatment": "Consult a local agricultural extension expert before applying any treatment.",
            "management": "Please consult a local agricultural expert.",
        }

    return info.copy()


if __name__ == "__main__":
    print("HarvestIQ Disease Guide")
    print("Total categories:", len(DISEASE_GUIDE))

    for category, details in DISEASE_GUIDE.items():
        print(category, "->", details["disease"])
