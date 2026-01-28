from typing import List, Dict, Optional
from collections import deque
import re
import asyncio
from urllib.parse import urlparse, urljoin

from playwright.async_api import async_playwright
from bs4 import BeautifulSoup
from markdownify import markdownify as md
