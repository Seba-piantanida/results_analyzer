# enrich_csv_with_tokenizer.py - Versione integrata con tokenizer e supporto tabelle multiple

import pandas as pd
import sqlite3
import re
import os
import numpy as np
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import logging
from typing import Dict, List, Optional, Tuple, Any
import warnings
from tqdm import tqdm
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import torch
import json
import tiktoken

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

# Disabilita progress bar di librerie esterne
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Lazy loading dei modelli NLP
nlp = None
embed_model = None
pca = None
scaler = StandardScaler()

def load_models():
    """Carica i modelli NLP solo quando necessario - SENZA progress bar"""
    global nlp, embed_model
    
    if nlp is None:
        try:
            # Disabilita output di spaCy
            import sys
            original_stdout = sys.stdout
            sys.stdout = open(os.devnull, 'w')
            nlp = spacy.load("en_core_web_sm")
            sys.stdout = original_stdout
        except OSError:
            logger.warning("Modello spaCy non trovato. Installare con: python -m spacy download en_core_web_sm")
            nlp = False
    
    if embed_model is None:
        try:
            # Disabilita progress bar di SentenceTransformer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
        except Exception as e:
            logger.warning(f"Errore caricamento SentenceTransformer: {e}")
            embed_model = False

AGG_FUNCTIONS = {"sum", "avg", "average", "max", "min", "count", "total", "mean", "median"}
COMPLEXITY_KEYWORDS = [
    "group", "order", "sort", "sum", "average", "mean", "filter", "where", "having",
    "top", "limit", "most", "least", "more than", "less than", "greater", "smaller",
    "compared to", "difference", "total", "change", "per", "each", "across",
    "join", "inner", "outer", "left", "right", "union", "intersect", "except",
    "distinct", "unique", "duplicate", "aggregate", "partition"
]

def is_numeric_type(sql_type: str) -> bool:
    """Verifica se un tipo SQL è numerico"""
    if sql_type is None:
        return False
    numeric_keywords = ["int", "real", "double", "float", "decimal", "numeric", "number"]
    return any(kw in sql_type.lower() for kw in numeric_keywords)

def safe_db_operation(func):
    """Decorator per operazioni DB sicure"""
    def wrapper(*args, **kwargs):
        conn = None
        try:
            return func(*args, **kwargs)
        except sqlite3.Error as e:
            logger.error(f"Errore database: {e}")
            return None
        except Exception as e:
            logger.error(f"Errore generico in {func.__name__}: {e}")
            return None
        finally:
            if conn:
                conn.close()
    return wrapper

def parse_table_names(table_name_str: str) -> List[str]:
    """Estrae i nomi delle tabelle da una stringa che può contenere più tabelle separate da virgole"""
    if pd.isna(table_name_str) or not isinstance(table_name_str, str):
        return []
    
    # Rimuovi spazi extra e split per virgole
    tables = [table.strip() for table in str(table_name_str).split(',')]
    # Rimuovi stringhe vuote
    tables = [table for table in tables if table]
    
    return tables

# ========================================
# FUNZIONI TOKENIZER INTEGRATE
# ========================================

def get_table_schema_and_data(db_path: str, table_names: List[str]) -> Dict[str, Any]:
    """
    Estrae schema e dati dalle tabelle SQLite specificate.
    
    Args:
        db_path: Path al database SQLite
        table_names: Lista dei nomi delle tabelle da estrarre
    
    Returns:
        Dizionario con le informazioni delle tabelle in formato JSON
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        dataset = {}
        
        for table_name in table_names:
            table_name = table_name.strip()
            
            # Ottieni schema della tabella
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns_info = cursor.fetchall()
            
            if not columns_info:
                logger.warning(f"Table {table_name} not found in {db_path}")
                continue
            
            # Estrai nomi delle colonne
            columns = [col[1] for col in columns_info]
            
            # Ottieni tutti i dati della tabella (limitato per performance)
            cursor.execute(f"SELECT * FROM {table_name} LIMIT 1000")
            rows = cursor.fetchall()
            
            # Crea struttura dati per la tabella
            table_data = {
                "columns": columns,
                "rows": rows,
                "schema": {
                    col[1]: {
                        "type": col[2],
                        "not_null": bool(col[3]),
                        "default_value": col[4],
                        "primary_key": bool(col[5])
                    }
                    for col in columns_info
                }
            }
            
            dataset[table_name] = table_data
        
        conn.close()
        return dataset
        
    except sqlite3.Error as e:
        logger.error(f"Error accessing database {db_path}: {e}")
        return {}
    except Exception as e:
        logger.error(f"Unexpected error in get_table_schema_and_data: {e}")
        return {}

def create_prompt(query: str, dataset: Dict[str, Any]) -> str:
    """
    Crea il prompt completo utilizzando il template specificato.
    
    Args:
        query: La query SQL da eseguire
        dataset: I dati delle tabelle in formato JSON
    
    Returns:
        Il prompt completo formattato
    """
    # Converti il dataset in stringa JSON formattata
    dataset_str = json.dumps(dataset, indent=2, ensure_ascii=False)
    
    # Schema di output
    output_schema = """
{
  "table_name": "table name",
  "ordered_entries": [
    {
      entry0
    },
    {
      entry1
    },
    {
      entry2
    }
  ]
}"""
    
    # Template del prompt
    prompt_template = """You are a highly skilled data analyst. Always follow instructions carefully. Always respond strictly in valid JSON.

Objective:
- Respond accurately to the provided query using the given dataset(s).
- If any data fields are NULL, missing, or incomplete, **infer and fill** the missing information with the most logical and contextually appropriate value.
- **Never leave fields empty or set to null.** Always provide the best inferred value based on the dataset context.

Context:
- Here are the dataset(s):
{dataset_str}

Query:
- {prompt}

Output Format:
- Provide the response strictly in **valid JSON** format.
- Follow exactly this schema:
{output_schema}
- Do not include any explanatory text or notes outside the JSON.
- Ensure that all required fields are completed with non-null values."""
    
    return prompt_template.format(
        dataset_str=dataset_str,
        prompt=query,
        output_schema=output_schema
    )

def count_tokens(text: str, model: str = "gpt-4") -> int:
    """
    Conta i token utilizzando tiktoken per il modello specificato.
    
    Args:
        text: Il testo di cui contare i token
        model: Il modello per cui contare i token (default: gpt-4)
    
    Returns:
        Numero di token
    """
    try:
        # Verifica che tiktoken sia disponibile
        import tiktoken
        
        # Mappa dei modelli agli encoding
        model_encoding_map = {
            "gpt-4": "cl100k_base",
            "gpt-4-turbo": "cl100k_base", 
            "gpt-3.5-turbo": "cl100k_base",
            "text-davinci-003": "p50k_base",
            "text-davinci-002": "p50k_base",
            "code-davinci-002": "p50k_base"
        }
        
        # Usa l'encoding appropriato per il modello, default cl100k_base per GPT-4
        encoding_name = model_encoding_map.get(model, "cl100k_base")
        encoding = tiktoken.get_encoding(encoding_name)
        
        # Conta i token
        tokens = encoding.encode(text)
        return len(tokens)
        
    except ImportError:
        logger.warning("tiktoken non installato. Usando stima approssimativa.")
        # Fallback: stima approssimativa (1 token ≈ 4 caratteri per l'inglese)
        return len(text) // 4
    except Exception as e:
        logger.error(f"Error counting tokens: {e}")
        # Fallback: stima approssimativa
        return len(text) // 4

def calculate_token_count(db_path: str, table_name_str: str, query: str, model: str = "gpt-4") -> int:
    """
    Calcola il numero di token per un prompt completo basato sui dati del database.
    
    Args:
        db_path: Path al database SQLite
        table_name_str: Stringa con i nomi delle tabelle (separate da virgole)
        query: La query da includere nel prompt
        model: Modello per il conteggio dei token
    
    Returns:
        Numero di token del prompt completo
    """
    try:
        # Verifica che i parametri siano validi
        if pd.isna(db_path) or pd.isna(table_name_str) or pd.isna(query):
            return 0
        
        # Verifica che il database esista
        if not os.path.exists(db_path):
            logger.warning(f"Database non trovato: {db_path}")
            return 0
        
        # Parse i nomi delle tabelle
        table_names = parse_table_names(table_name_str)
        if not table_names:
            logger.warning(f"Nessuna tabella valida trovata in: {table_name_str}")
            return 0
        
        # Estrai i dati delle tabelle
        dataset = get_table_schema_and_data(db_path, table_names)
        if not dataset:
            logger.warning(f"Impossibile estrarre dati dalle tabelle: {table_names}")
            return 0
        
        # Crea il prompt completo
        full_prompt = create_prompt(query, dataset)
        
        # Conta i token
        token_count = count_tokens(full_prompt, model)
        
        return token_count
        
    except Exception as e:
        logger.error(f"Errore nel calcolo dei token: {e}")
        return 0

# ========================================
# FUNZIONI ORIGINALI ENRICH_CSV
# ========================================

@safe_db_operation
def analyze_single_table(db_path: str, table_name: str) -> Optional[Dict]:
    """Analizza una singola tabella del database"""
    if not os.path.exists(db_path):
        logger.error(f"Database non trovato: {db_path}")
        return None
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        # Info colonne
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = cursor.fetchall()
        
        if not columns:
            logger.warning(f"Tabella {table_name} non trovata o vuota")
            conn.close()
            return None
        
        col_names = [col[1] for col in columns]
        col_types = [col[2] for col in columns]
        
        # Carica dati con limite per performance
        try:
            df = pd.read_sql_query(f"SELECT * FROM {table_name} LIMIT 10000", conn)
        except Exception as e:
            logger.error(f"Errore lettura tabella {table_name}: {e}")
            conn.close()
            return None
        
        conn.close()
        
        if df.empty:
            return {
                "table_name": table_name,
                "num_columns": len(col_names),
                "num_rows": 0,
                "num_numeric_columns": 0,
                "num_categorical_columns": len(col_names),
                "numeric_categorical_ratio": 0,
                "avg_unique_vals": 0,
                "max_unique_vals": 0,
                "data_sparsity": 1.0
            }
        
        # Classificazione colonne migliorata
        numeric_cols = []
        categorical_cols = []
        
        for col_name, col_type in zip(col_names, col_types):
            if col_name in df.columns:
                if is_numeric_type(col_type) or pd.api.types.is_numeric_dtype(df[col_name]):
                    numeric_cols.append(col_name)
                else:
                    categorical_cols.append(col_name)
        
        # Metriche avanzate
        sparsity = (df.isnull().sum() / len(df)).mean()
        avg_cardinality = df.nunique().mean()
        max_cardinality = df.nunique().max()

        normalized_cardinality = (df.nunique() / len(df)).mean()
        
        # Distribuzione tipi di dati
        data_type_distribution = df.dtypes.value_counts(normalize=True).to_dict()
        
        return {
            "table_name": table_name,
            "num_columns": len(col_names),
            "num_rows": len(df),
            "num_numeric_columns": len(numeric_cols),
            "num_categorical_columns": len(categorical_cols),
            "numeric_categorical_ratio": len(numeric_cols) / max(len(categorical_cols), 1),
            "avg_unique_vals": avg_cardinality,
            "max_unique_vals": max_cardinality,
            "normalized_cardinality": normalized_cardinality,
            "data_sparsity": sparsity,
            "columns": col_names,
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "data_type_distribution": data_type_distribution
        }
        
    except Exception as e:
        logger.error(f"Errore nell'analisi della tabella {table_name}: {e}")
        return None

def aggregate_table_analyses(table_analyses: List[Dict]) -> Dict:
    """Aggrega le analisi di più tabelle in un'unica analisi combinata"""
    if not table_analyses:
        return {
            "num_tables": 0,
            "total_columns": 0,
            "total_rows": 0,
            "total_numeric_columns": 0,
            "total_categorical_columns": 0,
            "avg_numeric_categorical_ratio": 0,
            "avg_unique_vals": 0,
            "max_unique_vals": 0,
            "avg_data_sparsity": 0,
            "table_names": []
        }
    
    # Filtra le analisi valide
    valid_analyses = [analysis for analysis in table_analyses if analysis is not None]
    
    if not valid_analyses:
        return {
            "num_tables": 0,
            "total_columns": 0,
            "total_rows": 0,
            "total_numeric_columns": 0,
            "total_categorical_columns": 0,
            "avg_numeric_categorical_ratio": 0,
            "avg_unique_vals": 0,
            "max_unique_vals": 0,
            "avg_data_sparsity": 0,
            "table_names": []
        }
    
    # Aggrega le metriche
    total_columns = sum(a["num_columns"] for a in valid_analyses)
    total_rows = sum(a["num_rows"] for a in valid_analyses)
    total_numeric_columns = sum(a["num_numeric_columns"] for a in valid_analyses)
    total_categorical_columns = sum(a["num_categorical_columns"] for a in valid_analyses)
    
    # Medie ponderate e aggregate
    avg_numeric_categorical_ratio = np.mean([a["numeric_categorical_ratio"] for a in valid_analyses])
    avg_unique_vals = np.mean([a["avg_unique_vals"] for a in valid_analyses])
    max_unique_vals = max(a["max_unique_vals"] for a in valid_analyses)
    avg_data_sparsity = np.mean([a["data_sparsity"] for a in valid_analyses])
    
    table_names = [a["table_name"] for a in valid_analyses]
    
    return {
        "num_tables": len(valid_analyses),
        "total_columns": total_columns,
        "total_rows": total_rows,
        "total_numeric_columns": total_numeric_columns,
        "total_categorical_columns": total_categorical_columns,
        "avg_columns_per_table": total_columns / len(valid_analyses),
        "avg_rows_per_table": total_rows / len(valid_analyses),
        "avg_numeric_categorical_ratio": avg_numeric_categorical_ratio,
        "avg_unique_vals": avg_unique_vals,
        "max_unique_vals": max_unique_vals,
        "avg_data_sparsity": avg_data_sparsity,
        "table_names": table_names,
        # Manteniamo compatibilità con le metriche originali usando i totali
        "num_columns": total_columns,
        "num_rows": total_rows,
        "num_numeric_columns": total_numeric_columns,
        "num_categorical_columns": total_categorical_columns,
        "numeric_categorical_ratio": avg_numeric_categorical_ratio
    }

def analyze_tables(db_path: str, table_names_str: str) -> Optional[Dict]:
    """Analizza una o più tabelle del database"""
    table_names = parse_table_names(table_names_str)
    
    if not table_names:
        logger.error(f"Nessun nome tabella valido trovato in: {table_names_str}")
        return None
    
    # Analizza ogni tabella singolarmente
    table_analyses = []
    for table_name in table_names:
        analysis = analyze_single_table(db_path, table_name)
        if analysis is not None:
            table_analyses.append(analysis)
        else:
            logger.warning(f"Impossibile analizzare la tabella: {table_name}")
    
    # Aggrega i risultati
    return aggregate_table_analyses(table_analyses)

def analyze_query_advanced(sql_query: str, table_info: Dict) -> Dict:
    """Analisi avanzata della query SQL"""
    if not isinstance(sql_query, str) or pd.isna(sql_query):
        sql = ""   # fallback vuoto se non è stringa
    else:
        sql = sql_query.lower().strip()
    
    # Conta clausole SQL
    clauses = {
        "has_where": "where" in sql,
        "has_group_by": "group by" in sql,
        "has_having": "having" in sql,
        "has_order_by": "order by" in sql,
        "has_limit": "limit" in sql,
        "has_distinct": "distinct" in sql,
        "has_join": any(join_type in sql for join_type in ["join", "inner join", "left join", "right join", "outer join"]),
        "has_subquery": "(" in sql and "select" in sql.split("(")[1] if "(" in sql else False,
        "has_union": "union" in sql,
        "has_aggregation": any(agg in sql for agg in AGG_FUNCTIONS)
    }

    # Estrae il valore del LIMIT se presente
    limit_value = None
    if clauses["has_limit"]:
        # Cerca pattern LIMIT seguito da numero (opzionalmente con OFFSET)
        limit_match = re.search(r"limit\s+(\d+)(?:\s+offset\s+\d+)?", sql, re.IGNORECASE)
        if not limit_match:
            # Cerca anche il pattern LIMIT offset, number (MySQL style)
            limit_match = re.search(r"limit\s+\d+\s*,\s*(\d+)", sql, re.IGNORECASE)
        
        if limit_match:
            try:
                limit_value = int(limit_match.group(1))
            except (ValueError, IndexError):
                limit_value = None
    
    # Conta colonne selezionate (usa total_columns invece di num_columns per compatibilità)
    total_columns = table_info.get("total_columns", table_info.get("num_columns", 0))
    
    if "select *" in sql:
        num_selected = total_columns
    else:
        select_match = re.search(r"select\s+(.*?)\s+from", sql, re.DOTALL | re.IGNORECASE)
        if select_match:
            selected = select_match.group(1)
            # Rimuovi funzioni aggregate per contare colonne reali
            selected_clean = re.sub(r'\w+\([^)]+\)', '', selected)
            num_selected = len([s.strip() for s in selected_clean.split(",") if s.strip()])
        else:
            num_selected = 0
    
    # Analizza ORDER BY
    order_cols = []
    order_match = re.search(r"order\s+by\s+(.*?)(?:limit|$)", sql, re.IGNORECASE | re.DOTALL)
    if order_match:
        order_expr = order_match.group(1)

        # Prendi colonne tra apici ('colonna con spazi') o identificatori semplici
        order_cols = re.findall(r"'([^']+)'|\"([^\"]+)\"|(\w+)", order_expr)

        # Flatten risultati e togli None
        order_cols = [col for group in order_cols for col in group if col]

        # Filtra asc/desc
        order_cols = [col for col in order_cols if col.lower() not in ("asc", "desc")]

    # Complessità sintattica
    syntax_complexity = (
        len(clauses) +
        num_selected * 0.5 +
        len(order_cols) * 0.3 +
        sql.lower().count("and") + sql.lower().count("or") +
        sql.count("(") * 0.2
    )

    return {
        "num_selected_columns": num_selected,
        "num_order_columns": len(order_cols),
        "limit_value": limit_value,
        "syntax_complexity": syntax_complexity,
        **clauses
    }

def query_complexity_score_advanced(text: str, df: pd.DataFrame) -> Dict:
    """Calcolo avanzato della complessità della query - SENZA progress bar interne"""
    if not nlp or not embed_model:
        # Fallback senza NLP
        return {
            "query_complexity": len(text) * 0.01,
            "text_length": len(text),
            "num_tokens": len(text.split()),
            "num_words": len([w for w in text.split() if w.isalpha()]),
            "keyword_score": sum(kw in text.lower() for kw in COMPLEXITY_KEYWORDS[:10]),
            "semantic_complexity": 0
        }
    
    try:
        doc = nlp(text)
        
        # Feature linguistiche dettagliate
        num_tokens = len(doc)
        num_words = len([t for t in doc if t.is_alpha])
        num_nouns = len([t for t in doc if t.pos_ == "NOUN"])
        num_verbs = len([t for t in doc if t.pos_ == "VERB"])
        num_adjectives = len([t for t in doc if t.pos_ == "ADJ"])
        num_entities = len(doc.ents)
        
        # Complessità sintattica
        num_clauses = len([t for t in doc if t.dep_ in ("advcl", "relcl", "ccomp", "xcomp")])
        avg_sentence_length = np.mean([len(sent) for sent in doc.sents]) if list(doc.sents) else 0
        
        # Keyword semantiche
        keyword_score = sum(kw in text.lower() for kw in COMPLEXITY_KEYWORDS)
        
        # Complessità semantica con embedding - SENZA progress bar
        semantic_complexity = 0
        try:
            if len(df) > 1:
                all_texts = df["query"].dropna().tolist()
                if len(all_texts) > 1:
                    # Disabilita progress bar per encode
                    all_embeddings = embed_model.encode(all_texts[:1000], show_progress_bar=False)
                    
                    global pca
                    if pca is None:
                        pca = PCA(n_components=min(3, len(all_embeddings[0])))
                        pca.fit(all_embeddings)
                    
                    text_embedding = embed_model.encode([text], show_progress_bar=False)
                    semantic_complexity = float(np.abs(pca.transform(text_embedding)[0][0]))
        except Exception as e:
            logger.warning(f"Errore calcolo complessità semantica: {e}")
            semantic_complexity = 0
        
        # Punteggio complessità aggregato normalizzato
        complexity_score = (
            0.15 * min(num_tokens / 50, 1) +  # Normalizza tokens
            0.10 * min(num_nouns / 20, 1) +   # Normalizza sostantivi
            0.10 * min(num_verbs / 10, 1) +   # Normalizza verbi
            0.05 * min(len(text) / 500, 1) +  # Normalizza lunghezza
            0.15 * min(num_clauses / 5, 1) +  # Normalizza clausole
            0.15 * min(keyword_score / 10, 1) +  # Normalizza keywords
            0.20 * min(semantic_complexity / 5, 1) +  # Normalizza semantica
            0.10 * min(avg_sentence_length / 30, 1)   # Normalizza lunghezza frasi
        )
        
        return {
            "query_complexity": complexity_score,
            "text_length": len(text),
            "num_tokens": num_tokens,
            "num_words": num_words,
            "num_nouns": num_nouns,
            "num_verbs": num_verbs,
            "num_adjectives": num_adjectives,
            "num_entities": num_entities,
            "num_clauses": num_clauses,
            "avg_sentence_length": avg_sentence_length,
            "keyword_score": keyword_score,
            "semantic_complexity": semantic_complexity
        }
        
    except Exception as e:
        logger.error(f"Errore analisi NLP: {e}")
        # Fallback semplificato
        return {
            "query_complexity": len(text) * 0.01,
            "text_length": len(text),
            "num_tokens": len(text.split()),
            "keyword_score": sum(kw in text.lower() for kw in COMPLEXITY_KEYWORDS[:5]),
            "semantic_complexity": 0
        }

def main(input_csv: str, output_csv: str):
    """Funzione principale con UNICA progress bar globale, supporto per tabelle multiple e calcolo token"""
    try:
        # Carica CSV
        print("📂 Caricamento CSV...")
        df = pd.read_csv(input_csv)
        logger.info(f"Caricato CSV con {len(df)} righe")
        
        # Verifica colonne necessarie
        required_cols = ["db_path", "table_name", "SQL_query", "query"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Colonne mancanti: {missing_cols}")
        
        # Carica modelli una sola volta all'inizio
        print("🤖 Caricamento modelli NLP...")
        load_models()
        print("✅ Modelli caricati")
        
        # Verifica disponibilità tiktoken
        try:
            import tiktoken
            tokenizer_available = True
            print("✅ tiktoken disponibile per conteggio token")
        except ImportError:
            tokenizer_available = False
            print("⚠️  tiktoken non disponibile - verrà usata stima approssimativa")
        
        new_features = []
        errors = 0
        multi_table_count = 0
        total_tokens = 0
        
        # 🎯 UNICA PROGRESS BAR GLOBALE
        print(f"🚀 Elaborazione di {len(df)} righe...")
        with tqdm(total=len(df), desc="Processando", unit="righe", 
                  bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}") as pbar:
            
            for i, row in df.iterrows():
                try:
                    # Controlla se ci sono tabelle multiple
                    table_names = parse_table_names(row["table_name"])
                    if len(table_names) > 1:
                        multi_table_count += 1
                    
                    # Update della descrizione con info corrente
                    pbar.set_postfix_str(f"Riga {i+1} | Tabelle: {len(table_names)} | Errori: {errors}")
                    
                    # Analisi tabelle (ora supporta tabelle multiple)
                    table_info = analyze_tables(row["db_path"], row["table_name"])
                    if table_info is None:
                        raise ValueError("Impossibile analizzare le tabelle")
                    
                    # Analisi query SQL
                    query_info = analyze_query_advanced(row["SQL_query"], table_info)
                    
                    # Analisi complessità linguistica
                    complexity_info = query_complexity_score_advanced(str(row["query"]), df)
                    
                    # ========================================
                    # CALCOLO TOKEN PROMPT - NUOVA FUNZIONALITÀ
                    # ========================================
                    
                    # Calcola il numero di token per il prompt completo
                    model = row.get('model', 'gpt-4')  # Default a gpt-4 se non specificato
                    token_count = calculate_token_count(
                        row["db_path"], 
                        row["table_name"], 
                        row["query"], 
                        model
                    )
                    total_tokens += token_count
                    
                    # Aggiungi il conteggio token alle feature
                    token_info = {
                        "token_prompt_count": token_count,
                        "model_used_for_tokens": model
                    }
                    
                    # Combina tutte le feature
                    combined = {**table_info, **query_info, **complexity_info, **token_info}
                    
                    # Rimuovi liste e dizionari che non possono essere serializzati in CSV
                    combined = {k: v for k, v in combined.items() 
                               if not isinstance(v, (list, dict))}
                    
                except Exception as e:
                    logger.error(f"Errore alla riga {i}: {e}")
                    errors += 1
                    
                    # Feature di default in caso di errore
                    combined = {
                        "num_tables": None, "total_columns": None, "total_rows": None, 
                        "total_numeric_columns": None, "total_categorical_columns": None,
                        "avg_columns_per_table": None, "avg_rows_per_table": None,
                        "avg_numeric_categorical_ratio": None, "avg_unique_vals": None, 
                        "max_unique_vals": None, "avg_data_sparsity": None,
                        "num_columns": None, "num_rows": None, "num_numeric_columns": None,
                        "num_categorical_columns": None, "numeric_categorical_ratio": None,
                        "num_selected_columns": None, "num_order_columns": None,
                        "syntax_complexity": None, "query_complexity": None,
                        "text_length": None, "num_tokens": None, "keyword_score": None,
                        "semantic_complexity": None, "token_prompt_count": 0,
                        "model_used_for_tokens": None
                    }
                
                new_features.append(combined)
                
                # Aggiorna progress bar
                pbar.update(1)
        
        # Crea DataFrame delle feature e uniscilo al dataset originale
        print("📊 Creazione DataFrame finale...")
        features_df = pd.DataFrame(new_features)
        result = pd.concat([df, features_df], axis=1)
        
        # Crea directory di output se non exists
        os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else '.', exist_ok=True)
        
        # Salva risultato
        print("💾 Salvataggio risultati...")
        result.to_csv(output_csv, index=False)
        
        # Report finale
        print("\n" + "="*60)
        print("✅ ELABORAZIONE COMPLETATA!")
        print("="*60)
        print(f"📁 File input: {input_csv}")
        print(f"💾 File output: {output_csv}")
        print(f"📊 Righe elaborate: {len(df)}")
        print(f"🔢 Feature aggiunte: {len(features_df.columns)}")
        print(f"📋 Righe con tabelle multiple: {multi_table_count}")
        print(f"⚠️  Errori: {errors}/{len(df)} ({errors/len(df)*100:.1f}%)")
        
        # Statistiche sui token
        print(f"\n🔢 Statistiche Token:")
        token_counts = features_df['token_prompt_count'].dropna()
        if not token_counts.empty and token_counts.sum() > 0:
            print(f"   Token totali calcolati: {total_tokens:,}")
            print(f"   Token medi per prompt: {token_counts.mean():.2f}")
            print(f"   Token minimi: {token_counts.min()}")
            print(f"   Token massimi: {token_counts.max()}")
            print(f"   Tokenizer disponibile: {'✅ tiktoken' if tokenizer_available else '⚠️  Stima approssimativa'}")
        else:
            print("   Nessun token calcolato (tutti i valori sono 0)")
        
        # Statistiche descrittive delle nuove feature
        numeric_features = features_df.select_dtypes(include=[np.number])
        if not numeric_features.empty:
            print("\n📈 Statistiche feature numeriche:")
            print(numeric_features.describe())
        
        # Statistiche sulle tabelle multiple
        if multi_table_count > 0:
            print(f"\n🔗 Statistiche tabelle multiple:")
            print(f"   Righe con tabelle multiple: {multi_table_count}")
            print(f"   Percentuale: {multi_table_count/len(df)*100:.1f}%")
            
            # Analizza la distribuzione del numero di tabelle
            num_tables_series = features_df['num_tables'].dropna()
            if not num_tables_series.empty:
                print(f"   Media tabelle per riga: {num_tables_series.mean():.2f}")
                print(f"   Max tabelle per riga: {num_tables_series.max()}")
        
    except Exception as e:
        logger.error(f"❌ Errore fatale: {e}")
        raise

def process_single_csv_for_tokens_only(input_csv: str, output_csv: str = None):
    """
    Funzione per processare solo il conteggio token senza altre metriche
    (equivalente alla funzione del primo script ma integrata)
    """
    if output_csv is None:
        output_csv = input_csv
    
    # Leggi il CSV
    print(f"📂 Leggendo il CSV: {input_csv}")
    df = pd.read_csv(input_csv)
    
    # Verifica che tiktoken sia disponibile
    try:
        import tiktoken
        print("✅ tiktoken disponibile")
    except ImportError:
        print("❌ tiktoken non installato. Installalo con: pip install tiktoken")
        return
    
    # Inizializza la nuova colonna
    token_counts = []
    
    # Processa ogni riga
    print(f"🚀 Processando {len(df)} righe per conteggio token...")
    with tqdm(total=len(df), desc="Token count", unit="righe") as pbar:
        for index, row in df.iterrows():
            try:
                db_path = row['db_path']
                table_name_str = row['table_name']
                query = row['query']
                model = row.get('model', 'gpt-4')  # Default a gpt-4 se non specificato
                
                # Calcola token count
                token_count = calculate_token_count(db_path, table_name_str, query, model)
                token_counts.append(token_count)
                
                pbar.set_postfix_str(f"Token: {token_count}")
                
            except Exception as e:
                logger.error(f"Errore nella riga {index}: {e}")
                token_counts.append(0)
            
            pbar.update(1)
    
    # Aggiungi la nuova colonna al DataFrame
    df['token_prompt_count'] = token_counts
    
    # Salva il nuovo CSV
    print(f"💾 Salvando il CSV modificato: {output_csv}")
    df.to_csv(output_csv, index=False)
    
    print(f"\n✅ Processo token completato!")
    print(f"📊 Statistiche:")
    print(f"   Righe processate: {len(df)}")
    print(f"   Token totali calcolati: {sum(token_counts):,}")
    print(f"   Token medi per prompt: {sum(token_counts) / len(token_counts):.2f}")
    print(f"   Token minimi: {min(token_counts)}")
    print(f"   Token massimi: {max(token_counts)}")

if __name__ == "__main__":
    import sys
    
    # Supporto per diverse modalità di utilizzo
    if len(sys.argv) > 1:
        if sys.argv[1] == "--tokens-only":
            # Modalità solo token count
            input_csv = sys.argv[2] if len(sys.argv) > 2 else input("Inserisci il path del file CSV di input: ").strip()
            output_csv = sys.argv[3] if len(sys.argv) > 3 else None
            
            if not os.path.exists(input_csv):
                print(f"❌ Errore: File {input_csv} non trovato!")
                exit(1)
            
            process_single_csv_for_tokens_only(input_csv, output_csv)
            
        else:
            # Modalità completa (default)
            input_csv = sys.argv[1]
            output_csv = sys.argv[2] if len(sys.argv) > 2 else f"all_res_enrich/{input_csv.replace('.csv', '').replace('results_all_filtered/', '')}_enriched.csv"
            
            if not os.path.exists(input_csv):
                print(f"❌ Errore: File {input_csv} non trovato!")
                exit(1)
            
            main(input_csv, output_csv)
    else:
        # Modalità interattiva
        print("=== CSV Enrichment Tool con Token Counter ===")
        print("Modalità disponibili:")
        print("1. Analisi completa (tabelle + query + token)")
        print("2. Solo conteggio token")
        
        choice = input("Scegli modalità (1/2): ").strip()
        
        if choice == "2":
            input_csv = input("Inserisci il path del file CSV di input: ").strip()
            if not os.path.exists(input_csv):
                print(f"❌ Errore: File {input_csv} non trovato!")
                exit(1)
            
            output_csv = input("Inserisci il path del file CSV di output (Enter per sovrascrivere): ").strip()
            if not output_csv:
                output_csv = None
            
            process_single_csv_for_tokens_only(input_csv, output_csv)
        else:
            input_csv = input("Inserisci il path del file CSV di input: ").strip()
            if not os.path.exists(input_csv):
                print(f"❌ Errore: File {input_csv} non trovato!")
                exit(1)
            
            output_csv = input("Inserisci il path del file CSV di output: ").strip()
            if not output_csv:
                output_csv = f"all_res_enrich/{input_csv.replace('.csv', '').replace('results_all_filtered/', '')}_enriched.csv"
            
            main(input_csv, output_csv)
    
    # Invia notifica se configurata
    try:
        load_dotenv()  
        requests.post(
            f"{os.getenv('NTFY_SERVER')}",
            data=f"CSV enrichment with tokenizer completed",
            auth=(f"{os.getenv('NTFY_USR')}", f"{os.getenv('NTFY_PW')}")
        )
        
    except Exception as e:
        print('Error sending notification:', e)