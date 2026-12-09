import shutil
from icrawler.builtin import GoogleImageCrawler

classes = [
    "Corn_Blight",
    "Corn_Common_Rust",
    "Corn_Gray_Leaf_Spot",
    "Corn_Healthy",
    "Cotton_Aphids",
    "Cotton_Army worm",
    "Cotton_Bacterial blight",
    "Cotton_Healthy",
    "Jute_Cescospora Leaf Spot",
    "Jute_Golden Mosaic",
    "Jute_Healthy Leaf",
    "Rice_Bacterialblight",
    "Rice_Blast",
    "Rice_Brownspot",
    "Rice_Tungro",
    "Sugarcane_Healthy",
    "Sugarcane_Mosaic",
    "Sugarcane_RedRot",
    "Sugarcane_Rust",
    "Sugarcane_Yellow",
    "Wheat_Healthy",
    "Wheat_septoria",
    "Wheat_stripe_rust",
]

for cls in classes:
  query = cls.replace("_", " ") + " plant leaf"
  crawler = GoogleImageCrawler(storage={"root_dir": f"crop_dataset/{cls}"})
  crawler.crawl(keyword=query, max_num=10)

shutil.make_archive("crop_disease_images", "zip", "crop_dataset")