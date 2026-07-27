
import os
import re
from bs4 import BeautifulSoup
from scraper.config import BASE_DOMAIN

def convert_to_markdown_table(table_element):
    """Converts a standard HTML table into a clean Markdown table format."""
    markdown_lines = ["\n[TABLE START]"]
    rows = table_element.find_all('tr')
    
    if not rows:
        return ""
        
    for index, row in enumerate(rows):
        cells = row.find_all(['th', 'td'])
        cell_texts = [cell.get_text(separator=' ', strip=True).replace("|", "\\|") for cell in cells]
        
        if not cell_texts:
            continue
            
        row_str = "| " + " | ".join(cell_texts) + " |"
        markdown_lines.append(row_str)
        
        # Inject Markdown table header underline rule
        if index == 0:
            divider = "| " + " | ".join(["---"] * len(cell_texts)) + " |"
            markdown_lines.append(divider)
            
    markdown_lines.append("[TABLE END]\n")
    return "\n".join(markdown_lines)

def clean_and_format_text(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    
    # Strip unnecessary boilerplate components
    for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        element.decompose()

    # Locate the core content container
    content_container = soup.find('main') or \
                        soup.find(id='main-content') or \
                        soup.find('div', class_=re.compile(r'Content|Body|Layout')) or \
                        soup.find('body')

    h1_element = content_container.find('h1')
    page_title = h1_element.get_text(strip=True) if h1_element else None

    extracted_lines = []

    # Traverse elements sequentially
    for child in content_container.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'table']):
        
        # Exclude "Next Steps" and everything below it
        if child.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            heading_text = child.get_text(strip=True)
            if "next steps" in heading_text.lower():
                break 
        
        # Process Tables into Markdown
        if child.name == 'table':
            md_table = convert_to_markdown_table(child)
            if md_table:
                extracted_lines.append(md_table)
            
        # Process Headings
        elif child.name in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6']:
            text = child.get_text(strip=True)
            if text:
                extracted_lines.append(f"\n--- {text} ---\n")
                
        # Process List Items (With internal Markdown Link parsing)
        elif child.name == 'li':
            for a_tag in child.find_all('a', href=True):
                href = a_tag['href'].strip()
                if href.startswith('/'):
                    href = f"https://www.hdb.gov.sg{href}"
                a_tag.replace_with(f" [{a_tag.get_text(strip=True)}]({href}) ")

            text = child.get_text(separator=' ', strip=True)
            text = re.sub(r'\s+', ' ', text)
            if text:
                extracted_lines.append(f"- {text}")
                
        # Process Paragraphs (With internal Markdown Link parsing)
        elif child.name == 'p':
            for a_tag in child.find_all('a', href=True):
                href = a_tag['href'].strip()
                if href.startswith('/'):
                    href = f"https://www.hdb.gov.sg{href}"
                a_tag.replace_with(f" [{a_tag.get_text(strip=True)}]({href}) ")

            text = child.get_text(separator=' ', strip=True)
            text = re.sub(r'\s+', ' ', text)
            if text:
                extracted_lines.append(text)

    # Handle duplicate text lines
    final_blocks = []
    seen_normalized_texts = set()
    
    for line in extracted_lines:
        trimmed = line.strip()
        if not trimmed:
            continue
            
        normalized = re.sub(r'^[-\s•*]+', '', trimmed).lower().replace(" ", "")
        
        if trimmed.startswith("---") or trimmed.startswith("[TABLE") or trimmed.startswith("|"):
            final_blocks.append(line)
        else:
            if normalized not in seen_normalized_texts:
                final_blocks.append(line)
                if len(normalized) > 10: 
                    seen_normalized_texts.add(normalized)

    return "\n\n".join(final_blocks), page_title