import os
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

# Import components from package folders
from scraper.config import PARENT_URL, OUTPUT_FILENAME, VIEWPORT_WIDTH, VIEWPORT_HEIGHT, USER_AGENT, DATA_DIR
from scraper.crawler import discover_child_and_subchild_urls
from scraper.parser import clean_and_format_text

def run_pipeline():
    # Ensure target storage directories exist before writing
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print(f"Starting optimised crawler & scraper pipeline. Output file: {OUTPUT_FILENAME}\n")

    with sync_playwright() as p:
            browser = p.chromium.launch(headless=False)
            context = browser.new_context(
                viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
                user_agent=USER_AGENT
            )
            page = context.new_page()

            # 1. Discover the links to be extracted
            master_target_list = discover_child_and_subchild_urls(page, PARENT_URL)
            print(f"\nDiscovery complete! Found {len(master_target_list)} unique descendant pages to scrape.\n")
            
            # Open output text file stream to append data blocks sequentially
            with open(OUTPUT_FILENAME, "w", encoding="utf-8") as outfile:

                # 2. Iterate and scrape content 
                for index, target_url in enumerate(master_target_list, 1):
                    print(f"[{index}/{len(master_target_list)}] Scraping content: {target_url}")
                    try:
                        page.goto(target_url, wait_until="load", timeout=45000)
                        page.wait_for_timeout(3000) 
                        
                        rendered_html = page.content()
                        processed_text, h1_title = clean_and_format_text(rendered_html)
                        
                        doc_label = h1_title if h1_title else urlparse(target_url).path.split('/')[-1]
                        
                        # Structural metadata 
                        outfile.write(f"=== START OF DOCUMENT: {doc_label} ===\n")
                        outfile.write(f"[METADATA_SOURCE_URL: {target_url}]\n\n")
                        outfile.write(processed_text)
                        outfile.write(f"\n\n=== END OF DOCUMENT: {doc_label} ===\n\n\n")
                        
                        print(f"--> Appended document '{doc_label}' successfully.\n")
                        
                    except Exception as e:
                        print(f"--> Error processing page {target_url}: {str(e)}\n")
                       
            context.close()
            browser.close()
            
    print(f"Scraping completed! Your HDB scrapped data file is ready at: {os.path.abspath(OUTPUT_FILENAME)}")