"""Resource Agent — finds and ranks learning resources using Tavily MCP."""
import os
import json
import asyncio
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile, Resource
from agents.llm_client import get_llm

_STYLE_HINTS = {
    "Visual": "tutorial video diagram infographic visual",
    "Auditory": "podcast lecture audio explanation talk",
    "Reading": "article guide documentation deep-dive",
    "Kinesthetic": "hands-on project exercise practice lab",
}

_SYSTEM = "You are a learning resource curator. Return valid JSON only — no prose."

_TAVILY_MCP_URL = (
    f"https://mcp.tavily.com/mcp/?tavilyApiKey={os.getenv('TAVILY_API_KEY', '')}"
)


def search_resources(topic: str, profile: LearnerProfile) -> List[Resource]:
    """Search Tavily for resources + YouTube, then rank/format with LLM."""
    results    = _tavily_search(topic, profile)
    yt_results = _youtube_search(topic)
    combined   = results + yt_results

    if combined:
        resources = _rank_with_llm(combined, topic, profile)
    else:
        resources = _generate_with_llm(topic, profile)

    filtered = [r for r in resources if r.url not in profile.used_resources]
    return filtered[:6]


async def _mcp_search(query: str, max_results: int = 12) -> list:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    async with MultiServerMCPClient(
        {"tavily": {"url": _TAVILY_MCP_URL, "transport": "streamable_http"}}
    ) as client:
        tools = client.get_tools()
        tool = next((t for t in tools if "search" in t.name.lower()), None)
        if tool is None:
            return []
        result = await tool.ainvoke({"query": query, "max_results": max_results})
        if isinstance(result, list):
            return result
        if isinstance(result, str):
            try:
                return json.loads(result)
            except Exception:
                return []
        return []


def _run_mcp(query: str, max_results: int = 12) -> list:
    try:
        try:
            asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, _mcp_search(query, max_results))
                return future.result()
        except RuntimeError:
            return asyncio.run(_mcp_search(query, max_results))
    except Exception as e:
        print(f"[ResourceAgent] MCP error: {e}")
        return []


def _tavily_search(topic: str, profile: LearnerProfile) -> list:
    hint = _STYLE_HINTS.get(profile.style, "tutorial guide")
    return _run_mcp(f"{topic} {hint} learn tutorial", max_results=12)


def _youtube_search(topic: str) -> list:
    return _run_mcp(f"site:youtube.com {topic} tutorial explained learn", max_results=5)


def _rank_with_llm(search_results: list, topic: str, profile: LearnerProfile) -> List[Resource]:
    llm = get_llm(temperature=0.2)
    snippets = json.dumps([
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")[:250]}
        for r in search_results
    ], indent=2)

    prompt = f"""Topic: {topic}
Learner style: {profile.style}
Goal: {profile.goal}

Search results (includes YouTube hits):
{snippets}

Return the 5-6 best resources as a JSON array.
IMPORTANT: include at least 3 YouTube video links (use the real youtube.com URLs from the search results).
Mix types: YouTube videos, articles, documentation, courses, PDFs (type="pdf"), slide decks (type="slides").

[{{
  "title": "...",
  "url": "...",
  "type": "article|video|documentation|course|pdf|PPT",
  "estimated_time": 15,
  "quality_score": 0.85,
  "style_tags": ["{profile.style}"],
  "description": "2-sentence description of what the learner gains"
}}]"""

    try:
        resp = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        data = json.loads(_strip_fences(resp.content))
        return [Resource(**r) for r in data]
    except Exception as e:
        print(f"[ResourceAgent] LLM rank error: {e}")
        return _generate_with_llm(topic, profile)


def _generate_with_llm(topic: str, profile: LearnerProfile) -> List[Resource]:
    llm = get_llm(temperature=0.4)
    prompt = f"""Suggest 6 well-known online resources for learning: {topic}
Goal: {profile.goal}. Style: {profile.style}.

REQUIRED mix:
- 3 YouTube videos (real youtube.com/watch?v= URLs — well-known channels like freeCodeCamp, Fireship, TechWithTim, Traversy Media, NetworkChuck, etc.)
- 1 article or blog post
- 1 official documentation page
- 1 PDF cheatsheet or reference (use real .pdf URLs from cheatography.com, quickref.me, official docs, or arxiv.org)
- 1 slide deck (slideshare.net or speakerdeck.com; type="slides")

Return JSON array only:
[{{"title":"...","url":"https://...","type":"article|video|documentation|course|pdf|slides","estimated_time":15,"quality_score":0.8,"style_tags":["{profile.style}"],"description":"2 sentences on what the learner gains"}}]"""

    try:
        resp = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        data = json.loads(_strip_fences(resp.content))
        return [Resource(**r) for r in data]
    except Exception:
        return [
            Resource(
                title=f"Introduction to {topic}",
                url="https://www.google.com/search?q=" + topic.replace(" ", "+"),
                type="article",
                estimated_time=20,
                description=f"Search for introductory materials on {topic}.",
            ),
            Resource(
                title=f"{topic} — YouTube tutorials",
                url="https://www.youtube.com/results?search_query=" + topic.replace(" ", "+") + "+tutorial",
                type="video",
                estimated_time=30,
                description=f"YouTube video tutorials covering {topic} from scratch.",
            ),
        ]


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
