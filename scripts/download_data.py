import os
import urllib.request

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2021/2021-04-20/netflix_titles.csv"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "netflix_titles.csv")

def download_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if os.path.exists(OUTPUT_PATH):
        print(f"Dataset already exists at: {OUTPUT_PATH}")
        return
    
    print(f"Downloading Netflix dataset from: {URL}")
    try:
        urllib.request.urlretrieve(URL, OUTPUT_PATH)
        print(f"Downloaded successfully to: {OUTPUT_PATH}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        # Fallback to another repository just in case
        fallback_url = "https://raw.githubusercontent.com/byui-cse/cse450-course/master/data/netflix_titles.csv"
        print(f"Trying fallback URL: {fallback_url}")
        try:
            urllib.request.urlretrieve(fallback_url, OUTPUT_PATH)
            print(f"Fallback downloaded successfully to: {OUTPUT_PATH}")
        except Exception as e2:
            print(f"Error downloading from fallback: {e2}")
            raise

if __name__ == "__main__":
    download_dataset()
