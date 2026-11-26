from loguru import logger
from pyzotero import zotero
from omegaconf import DictConfig, ListConfig
from .utils import glob_match
from .retriever import get_retriever_cls
from .protocol import CorpusPaper
import random
from datetime import datetime
from .reranker import get_reranker_cls
from .construct_email import render_email
from .utils import send_email
from openai import OpenAI
from tqdm import tqdm


def normalize_path_patterns(patterns: list[str] | ListConfig | None, config_key: str) -> list[str] | None:
    if patterns is None:
        return None

    if not isinstance(patterns, (list, ListConfig)):
        raise TypeError(
            f"config.zotero.{config_key} must be a list of glob patterns or null, "
            'for example ["2026/survey/**"]. Single strings are not supported.'
        )

    if any(not isinstance(pattern, str) for pattern in patterns):
        raise TypeError(f"config.zotero.{config_key} must contain only glob pattern strings.")

    return list(patterns)


# --- Rate limiting and retry for LLM calls (free-tier APIs such as Gemini allow ~15 requests/min) ---
import time as _time
from . import protocol as _protocol

_original_request_llm = _protocol._request_llm
_last_llm_call = [0.0]


def _request_llm_with_retry(openai_client, llm_params, messages, *args, **kwargs):
    interval = float(llm_params.get("min_interval_seconds", 0) or 0)
    max_retries = int(llm_params.get("rate_limit_retries", 5) or 0)
    for attempt in range(max_retries + 1):
        wait = interval - (_time.monotonic() - _last_llm_call[0])
        if wait > 0:
            _time.sleep(wait)
        try:
            return _original_request_llm(openai_client, llm_params, messages, *args, **kwargs)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if status in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = min(65, 15 * (attempt + 1))
                logger.info(f"LLM returned {status}, retrying in {backoff}s ({attempt + 1}/{max_retries})")
                _time.sleep(backoff)
                continue
            raise
        finally:
            _last_llm_call[0] = _time.monotonic()


_protocol._request_llm = _request_llm_with_retry


def add_translated_abstract(paper, openai_client, llm_params) -> None:
    """Translate the abstract with the LLM and append it below the TLDR in the email."""
    import html as _html
    import re as _re
    from .protocol import _request_llm
    if not paper.abstract:
        return
    lang = llm_params.get("translate_language", None) or llm_params.get("language", "Traditional Chinese")
    try:
        text = _request_llm(
            openai_client,
            llm_params,
            [
                {
                    "role": "system",
                    "content": (
                        f"You are a professional medical and scientific translator. Translate the paper abstract "
                        f"into {lang}. If the target is Chinese, use Traditional Chinese characters (Taiwan usage). "
                        "On first mention of each technical term, keep the original English in parentheses, "
                        "e.g. 全膝關節置換術 (total knee arthroplasty). Keep section labels such as BACKGROUND or "
                        "METHODS translated. Output only the translation, with no preface or explanation."
                    ),
                },
                {"role": "user", "content": paper.abstract},
            ],
        )
        text = _re.sub(r"<think>.*?</think>", "", text or "", flags=_re.DOTALL).strip()
        if not text:
            return
        translated = _html.escape(text).replace("\n", "<br>")
        paper.tldr = f"{paper.tldr}<br><br><strong>中文摘要：</strong><br>{translated}"
    except Exception as e:
        logger.warning(f"Failed to translate abstract of {paper.url}: {e}")


class Executor:
    def __init__(self, config:DictConfig):
        self.config = config
        self.include_path_patterns = normalize_path_patterns(config.zotero.include_path, "include_path")
        self.ignore_path_patterns = normalize_path_patterns(config.zotero.ignore_path, "ignore_path")
        self.retrievers = {
            source: get_retriever_cls(source)(config) for source in config.executor.source
        }
        self.reranker = get_reranker_cls(config.executor.reranker)(config)
        self.openai_client = OpenAI(api_key=config.llm.api.key, base_url=config.llm.api.base_url)
    def fetch_zotero_corpus(self) -> list[CorpusPaper]:
        logger.info("Fetching zotero corpus")
        zot = zotero.Zotero(self.config.zotero.user_id, 'user', self.config.zotero.api_key)
        collections = zot.everything(zot.collections())
        collections = {c['key']:c for c in collections}
        corpus = zot.everything(zot.items(itemType='conferencePaper || journalArticle || preprint'))
        corpus = [c for c in corpus if c['data']['abstractNote'] != '']
        def get_collection_path(col_key:str) -> str:
            if p := collections[col_key]['data']['parentCollection']:
                return get_collection_path(p) + '/' + collections[col_key]['data']['name']
            else:
                return collections[col_key]['data']['name']
        for c in corpus:
            paths = [get_collection_path(col) for col in c['data']['collections']]
            c['paths'] = paths
        logger.info(f"Fetched {len(corpus)} zotero papers")
        return [CorpusPaper(
            title=c['data']['title'],
            abstract=c['data']['abstractNote'],
            added_date=datetime.strptime(c['data']['dateAdded'], '%Y-%m-%dT%H:%M:%SZ'),
            paths=c['paths']
        ) for c in corpus]
    
    def filter_corpus(self, corpus:list[CorpusPaper]) -> list[CorpusPaper]:
        if self.include_path_patterns:
            logger.info(f"Selecting zotero papers matching include_path: {self.include_path_patterns}")
            corpus = [
                c for c in corpus
                if any(
                    glob_match(path, pattern)
                    for path in c.paths
                    for pattern in self.include_path_patterns
                )
            ]
        if self.ignore_path_patterns:
            logger.info(f"Excluding zotero papers matching ignore_path: {self.ignore_path_patterns}")
            corpus = [
                c for c in corpus
                if not any(
                    glob_match(path, pattern)
                    for path in c.paths
                    for pattern in self.ignore_path_patterns
                )
            ]
        if self.include_path_patterns or self.ignore_path_patterns:
            samples = random.sample(corpus, min(5, len(corpus)))
            samples = '\n'.join([c.title + ' - ' + '\n'.join(c.paths) for c in samples])
            logger.info(f"Selected {len(corpus)} zotero papers:\n{samples}\n...")
        return corpus

    
    def run(self):
        corpus = self.fetch_zotero_corpus()
        corpus = self.filter_corpus(corpus)
        if len(corpus) == 0:
            logger.error(f"No zotero papers found. Please check your zotero settings:\n{self.config.zotero}")
            return
        all_papers = []
        for source, retriever in self.retrievers.items():
            logger.info(f"Retrieving {source} papers...")
            papers = retriever.retrieve_papers()
            if len(papers) == 0:
                logger.info(f"No {source} papers found")
                continue
            logger.info(f"Retrieved {len(papers)} {source} papers")
            all_papers.extend(papers)
        logger.info(f"Total {len(all_papers)} papers retrieved from all sources")
        reranked_papers = []
        if len(all_papers) > 0:
            logger.info("Reranking papers...")
            reranked_papers = self.reranker.rerank(all_papers, corpus)
            reranked_papers = reranked_papers[:self.config.executor.max_paper_num]
            logger.info("Generating TLDR and affiliations...")
            for p in tqdm(reranked_papers):
                p.generate_tldr(self.openai_client, self.config.llm)
                p.generate_affiliations(self.openai_client, self.config.llm)
                if self.config.llm.get("translate_abstract", False):
                    add_translated_abstract(p, self.openai_client, self.config.llm)
        elif not self.config.executor.send_empty:
            logger.info("No new papers found. No email will be sent.")
            return
        logger.info("Sending email...")
        email_content = render_email(reranked_papers)
        send_email(self.config, email_content)
        logger.info("Email sent successfully")
