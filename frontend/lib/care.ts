export type Care = { inspect: string; followUp: string; source: string; url: string };

const photoGuide = "https://extension.umn.edu/agriculture/specialty-crops/diagnostic-help-for-fruit-and-vegetable-farmers";
const riceGuide = "https://ricetoday.irri.org/wp-content/uploads/2025/05/Safeguarding-Plant-Health-for-Sustainable-Rice-V2.pdf";
const cottonGuide = "https://agritech.tnau.ac.in/crop_protection/crop_prot_crop_insectpest%20_cotton.html";
const caneGuide = "https://agritech.tnau.ac.in/expert_system/sugar/faq.html";
const wheatGuide = "https://blog-crop-news.extension.umn.edu/2025/06/how-do-disease-management-decision.html";

function guide(inspect: string, followUp: string, source = "UMN Extension · field photography", url = photoGuide): Care {
  return { inspect, followUp, source, url };
}

const conditions: Record<string, Care> = {
  "Rice/Blast": guide("Check nearby rice leaves for spindle-shaped spots with pale centres. At heading, also inspect the neck below the grain head.", "Record which plants and growth stages are affected. Discuss nitrogen and water management with your local rice adviser.", "IRRI · rice plant health", riceGuide),
  "Rice/Bacterial Blight": guide("Compare yellowing and wilt on several rice plants, including seedlings at the edge of the affected patch.", "Track whether the patch expands and review the field’s drainage and fertilizer history with an adviser.", "IRRI · rice plant health", riceGuide),
  "Rice/Tungro": guide("Compare plant height and leaf colour in affected and unaffected rice hills.", "Mark the patch and ask a local adviser to check for tungro and leafhoppers before deciding on control.", "IRRI · rice plant health", riceGuide),
  "Rice/Brown Spot": guide("Look for brown spots on several rice leaves and record where they occur.", "Use a soil test to review nutrient balance. For the next sowing, choose quality seed.", "Texas A&M · rice disease handbook", "https://plantdiseasehandbook.tamu.edu/food-crops/cereal-crops/rice/"),
  "Corn/Common Rust": guide("Check both sides of corn leaves for raised brown pustules.", "Track new pustules on fresh leaves. If rust returns between seasons, ask about locally resistant hybrids.", "UMN Extension · common rust", "https://extension.umn.edu/agriculture/crop-production/corn/common-rust-on-corn"),
  "Corn/Gray Leaf Spot": guide("Look for rectangular grey or tan patches bounded by the leaf veins.", "Record spread during humid weather. Discuss crop rotation and hybrid resistance before the next planting.", "UMN Extension · gray leaf spot", "https://extension.umn.edu/agriculture/crop-production/corn/gray-leaf-spot-on-corn"),
  "Corn/Blight": guide("Photograph the edges of the affected areas on several corn leaves, including a nearby plant with healthy foliage.", "Mark the affected rows and compare them at the next field visit. Have the type of blight confirmed before choosing treatment."),
  "Cotton/Aphids": guide("Turn over young leaves and check tender shoots for clusters of small insects and sticky deposits.", "Check more plants across the plot and record how many carry aphids. Review the count with a local adviser.", "TNAU · cotton pests", cottonGuide),
  "Cotton/Army Worm": guide("Check cotton plants with fresh feeding damage for caterpillars. Photograph any you find.", "Revisit damaged plants to check for new chewing and confirm the pest before choosing controls.", "TNAU · cotton pests", cottonGuide),
  "Cotton/Bacterial Blight": guide("Inspect leaves and bolls on several plants. Note which parts show damage.", "Have the diagnosis confirmed and discuss rotation with a non-host crop for the following season.", "TNAU · bacterial blight of cotton", "https://agritech.tnau.ac.in/crop_protection/cotton_diseases/cotton_d9.html"),
  "Jute/Golden Mosaic": guide("Compare mottled leaves with unaffected jute and check nearby plants for whiteflies.", "Map newly affected plants and ask a local adviser to confirm mosaic before choosing insect control.", "Bangladesh Department of Agricultural Extension · jute", "https://www.bamis.gov.bd/en/diseases/1/all/10/"),
  "Jute/Cescospora Leaf Spot": guide("Take close-ups of both surfaces of spotted jute leaves and one unaffected leaf for comparison.", "Recheck the same plants for new spots. Bring the photos to a local extension officer if the affected area grows."),
  "Sugarcane/Rust": guide("Inspect both sides of cane leaves for elongated orange-brown marks.", "Track affected rows. Ask which locally adapted resistant varieties are available for the next planting.", "TNAU · sugarcane rust", "https://www.agritech.tnau.ac.in/crop_protection/sugarcane_diseases/sugarcane_d3.html"),
  "Sugarcane/Mosaic": guide("Compare the mottling on young leaves across several cane stools.", "Keep suspect stools out of the planting-material supply pending confirmation. Source healthy setts for planting.", "TNAU · sugarcane advice", caneGuide),
  "Sugarcane/Red Rot": guide("Mark suspect cane stools and have a local adviser examine the stalks for internal symptoms.", "Use confirmed disease-free planting material and discuss management of the affected stool before ratooning.", "TNAU · sugarcane advice", caneGuide),
  "Sugarcane/Yellow": guide("Record whether yellowing affects older or younger cane leaves and whether it occurs in patches.", "Compare photos over time and have an adviser assess the cause before changing fertilizer or starting treatment."),
  "Wheat/Septoria": guide("Check lower leaves for blotches and see whether symptoms reach the leaves beneath the flag leaf.", "Record crop stage and the highest affected leaf. Use these details for a local management decision.", "UMN Extension · wheat disease scouting", wheatGuide),
  "Wheat/Stripe Rust": guide("Check several wheat plants for narrow stripes of yellow-orange pustules.", "Track symptoms on upper leaves as the flag leaf emerges and share the growth stage with a local adviser.", "UMN Extension · stripe rust", "https://blog-crop-news.extension.umn.edu/2024/06/stripe-rust-of-wheat.html"),
};

export function careFor(crop: string, condition: string): Care {
  if (condition === "Healthy") return guide(
    `Keep this photo as a baseline and inspect several nearby ${crop.toLowerCase()} plants for similar leaf colour and growth.`,
    "At your next field visit, compare the same plants. Photograph both leaf surfaces if spots, curling or yellowing appear.",
  );
  return conditions[`${crop}/${condition}`] ?? guide(
    "Photograph the affected area and a healthy plant from the same plot.",
    "Share the photos and crop growth stage with a local extension officer for a field assessment.",
  );
}
