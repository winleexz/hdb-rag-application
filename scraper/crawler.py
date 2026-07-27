from urllib.parse import urlparse
from playwright.sync_api import Page

def fetch_links_from_page(page:Page, url, parent_path_clean, parsed_parent_netloc):
    """Helper function to load a single URL and grab its valid sub-directory links."""
    valid_links = set()
    try:
        page.goto(url, wait_until="load", timeout=45000)
        page.wait_for_timeout(2000)
        
        hrefs = page.evaluate("() => Array.from(document.querySelectorAll('a')).map(a => a.href)")
        for href in hrefs:
            if not href:
                continue
            parsed_href = urlparse(href)
            
            # Must match domain and start with the parent directory path
            if parsed_href.netloc == parsed_parent_netloc and parsed_href.path.startswith(parent_path_clean):
                clean_url = f"https://{parsed_href.netloc}{parsed_href.path.rstrip('/')}"
                # Must be structurally deeper than the parent URL itself
                if len(parsed_href.path.rstrip('/')) > len(parent_path_clean):
                    valid_links.add(clean_url)
    except Exception as e:
        print(f"--> Error extracting links from {url}: {str(e)}")
    return valid_links

def discover_child_and_subchild_urls(page:Page, target_parent_url):
    """Deep crawls the parent URL up to 2 levels down to catch children and sub-children, excluding the parent itself."""
    print(f"Deep Crawling Target: {target_parent_url}")
    
    parsed_parent = urlparse(target_parent_url)
    parent_path_clean = parsed_parent.path.rstrip('/')
    netloc = parsed_parent.netloc

    # Pass 1: Find direct child pages from the root URL
    print("Executing Pass 1: Scanning parent hub for child links...")
    child_urls = fetch_links_from_page(page, target_parent_url, parent_path_clean, netloc)
    print(f"--> Found {len(child_urls)} immediate child pages.")

    # Pass 2: Visit each child page to discover hidden sub-child pages
    print("Executing Pass 2: Scanning child pages for nested sub-child links...")
    all_discovered_urls = set(child_urls)
    
    for index, child_url in enumerate(list(child_urls), 1):
        print(f"    [{index}/{len(child_urls)}] Searching deep inside: {child_url}")
        subchild_urls = fetch_links_from_page(page, child_url, parent_path_clean, netloc)
        
        new_subchildren = subchild_urls - all_discovered_urls
        if new_subchildren:
            print(f"    ++++ Discovered {len(new_subchildren)} new sub-child pages here.")
            all_discovered_urls.update(new_subchildren)
            
    return sorted(list(all_discovered_urls))