# =============================================================================
#  Literature Topic Map  -  Shiny app
#
#  A simplified version for teaching. Upload exports from one or more
#  databases (Scopus, PubMed, Web of Science, OpenAlex, Embase, LILACS,
#  Dimensions, Lens, RIS files from Zotero / EndNote / Mendeley ...). The files
#  are merged, duplicates are removed, and the papers are grouped into topics
#  and shown on an interactive map.
#
#  Settings shown to users: embedding model, UMAP neighbourhood size, HDBSCAN
#  (minimum topic size, strictness, eom/leaf), number of terms in topic names,
#  words to remove from the names, and the random seed. Everything else uses
#  fixed values (see collect_cfg() in the server).
#
#  HOW TO RUN
#    1. Save this file as  app.R  inside an empty folder, e.g.  topic_map_app/
#    2. In R:   shiny::runApp("topic_map_app")     (or open app.R in RStudio and
#       click "Run App")
#
#  REQUIREMENTS
#    R packages : shiny, bslib (>= 0.6), DT, dplyr, tibble, stringr, readr,
#                 plotly, ggplot2, tidyr, htmlwidgets, rmarkdown, scales,
#                 jsonlite, stopwords, stringi, reticulate, bertopicr
#                 Recommended: cld3 (detects the language of each abstract);
#                 countrycode (country names in the Corpus tab); readxl (Excel
#                 files); zip (map download without pandoc).
#    Python     : a virtualenv (default name "r-bertopic") with
#                 sentence-transformers, bertopic, hdbscan, umap-learn and
#                 scikit-learn. To use another environment (a name or a path):
#                 Sys.setenv(CHW_TOPIC_VENV = "my-env")  before launching.
#    Internet   : only the first time an embedding model is used (it is
#                 downloaded from Hugging Face).
# =============================================================================

options(shiny.maxRequestSize = 500 * 1024^2)   # allow CSV uploads up to 500 MB

REQUIRED_PACKAGES <- c(
  "shiny", "bslib", "DT", "dplyr", "tibble", "stringr", "readr", "plotly",
  "htmlwidgets", "rmarkdown", "scales", "jsonlite", "stopwords",
  "reticulate", "bertopicr", "tidyr", "ggplot2"
)

missing_pkgs <- REQUIRED_PACKAGES[
  !vapply(REQUIRED_PACKAGES, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_pkgs) > 0L) {
  stop(
    "Please install the missing R packages first:\n  install.packages(c(",
    paste0('"', missing_pkgs, '"', collapse = ", "),
    "))",
    call. = FALSE
  )
}

if (utils::packageVersion("bslib") < "0.6.0") {
  stop("Please update bslib:  install.packages(\"bslib\")", call. = FALSE)
}

suppressPackageStartupMessages({
  library(shiny)
  library(dplyr)
  library(tibble)
  library(stringr)
  library(readr)
  library(plotly)
  library(scales)
  library(htmlwidgets)
  library(reticulate)
  library(bertopicr)
  library(bslib)
  library(DT)
  library(ggplot2)
})

# ---- Python environment ------------------------------------------------------

VENV_NAME <- Sys.getenv("CHW_TOPIC_VENV", unset = "r-bertopic")

# Where Python comes from:
#   1. On your computer: the virtualenv named above (default "r-bertopic").
#   2. On a server that already has a Python with the packages (Docker image,
#      or Posit Connect when RETICULATE_PYTHON points to a complete one).
#   3. Otherwise (e.g. Posit Connect Cloud): reticulate installs the packages
#      itself with py_require() the first time a map is built. This needs
#      reticulate 1.41 or later.

PY_PACKAGES <- c(
  "torch", "sentence-transformers", "bertopic", "hdbscan", "umap-learn",
  "scikit-learn"
)

python_has_modules <- function(python) {
  if (!nzchar(python) || !file.exists(python)) return(FALSE)
  status <- suppressWarnings(system2(
    python,
    c("-c", shQuote("import sentence_transformers, bertopic, hdbscan, umap, sklearn")),
    stdout = FALSE, stderr = FALSE
  ))
  identical(as.integer(status), 0L)
}

PY_ON_DEMAND <- FALSE
IS_HOSTED <- FALSE   # TRUE on a server: smaller batches to save memory

PY_SETUP_ERROR <- tryCatch(
  {
    hosted_python <- Sys.getenv("RETICULATE_PYTHON")
    
    if (reticulate::virtualenv_exists(VENV_NAME)) {
      reticulate::use_virtualenv(VENV_NAME, required = TRUE)
    } else if (python_has_modules(hosted_python)) {
      reticulate::use_python(hosted_python, required = TRUE)
      IS_HOSTED <- TRUE
    } else if (exists("py_require", envir = asNamespace("reticulate"))) {
      Sys.unsetenv("RETICULATE_PYTHON")
      # CPU-only PyTorch: a much smaller download than the default GPU build
      Sys.setenv(
        UV_INDEX = "pytorch=https://download.pytorch.org/whl/cpu",
        UV_INDEX_STRATEGY = "unsafe-best-match"
      )
      reticulate::py_require(PY_PACKAGES, python_version = "3.11")
      PY_ON_DEMAND <- TRUE
      IS_HOSTED <- TRUE
    } else {
      stop(
        "No Python environment with the topic-model packages was found, and this ",
        "version of reticulate cannot install them. Update reticulate to 1.41 or later."
      )
    }
    NULL
  },
  error = function(e) conditionMessage(e)
)

PY_REQUIRED_MODULES <- c(
  "sentence_transformers", "bertopic", "hdbscan", "umap", "sklearn"
)

# With on-demand installation the packages are checked when the first map is built.
PY_MISSING_MODULES <- if (!is.null(PY_SETUP_ERROR)) {
  PY_REQUIRED_MODULES
} else if (PY_ON_DEMAND) {
  character(0)
} else {
  PY_REQUIRED_MODULES[
    !vapply(PY_REQUIRED_MODULES, reticulate::py_module_available, logical(1))
  ]
}

# Embeddings are cached on disk so a re-run with the same texts and model is fast.
APP_CACHE_DIR <- tools::R_user_dir("chw_topic_app", which = "cache")

# ---- Embedding models offered in the drop-down --------------------------------
# Any other sentence-transformers model on Hugging Face can be typed in.

MODEL_CATALOG <- tibble::tribble(
  ~group, ~id, ~label, ~note,
  "English - general purpose",
  "sentence-transformers/all-MiniLM-L6-v2",
  "all-MiniLM-L6-v2 - small, fast (default)",
  "Small and fast. English. The model used in the original script; a good first choice.",
  "English - general purpose",
  "sentence-transformers/all-MiniLM-L12-v2",
  "all-MiniLM-L12-v2 - small",
  "A little deeper than L6 and still fast. English.",
  "English - general purpose",
  "sentence-transformers/all-mpnet-base-v2",
  "all-mpnet-base-v2 - medium, higher quality",
  "Larger and slower; often separates topics better. English.",
  "English - general purpose",
  "BAAI/bge-small-en-v1.5",
  "bge-small-en-v1.5 - small",
  "Small retrieval-oriented model with a 512-token window. English.",
  "English - general purpose",
  "BAAI/bge-base-en-v1.5",
  "bge-base-en-v1.5 - medium",
  "Medium retrieval-oriented model with a 512-token window. English.",
  "Multilingual",
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "paraphrase-multilingual-MiniLM-L12-v2 - 50+ languages",
  "For abstracts in several languages (Spanish, Portuguese, French, Indonesian...). Short default window, so chunking helps.",
  "Multilingual",
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
  "paraphrase-multilingual-mpnet-base-v2 - 50+ languages, large",
  "Larger multilingual model; slower, usually better.",
  "Scientific / biomedical",
  "sentence-transformers/allenai-specter",
  "allenai-specter - scientific papers",
  "Trained on scientific papers using citation information. English.",
  "Scientific / biomedical",
  "NeuML/pubmedbert-base-embeddings",
  "pubmedbert-base-embeddings - biomedical",
  "Biomedical (PubMed) sentence embeddings. English."
)

DEFAULT_MODEL <- "sentence-transformers/all-MiniLM-L6-v2"

MODEL_CHOICES <- lapply(
  split(
    MODEL_CATALOG,
    factor(MODEL_CATALOG$group, levels = unique(MODEL_CATALOG$group))
  ),
  function(d) stats::setNames(d$id, d$label)
)

DEFAULT_GENERIC_TERMS <- c(
  "study", "research", "training", "education", "health", "community",
  "worker", "workers", "chw", "chws"
)

DEFAULT_COLOR_COLUMNS <- c("Open access", "Domain", "Field", "Study design")

# ---- Small utilities ----------------------------------------------------------

`%||%` <- function(a, b) {
  if (is.null(a)) return(b)
  if (is.atomic(a) && length(a) == 1L && is.na(a)) return(b)
  if (length(a) == 0L) return(b)
  a
}

make_hash <- function(x) {
  f <- tempfile(fileext = ".rds")
  on.exit(unlink(f), add = TRUE)
  saveRDS(x, f, version = 2L, compress = FALSE)
  unname(tools::md5sum(f))
}

fmt_secs <- function(t0) {
  sprintf("%.1fs", as.numeric(difftime(Sys.time(), t0, units = "secs")))
}

guess_delim <- function(path) {
  first <- readLines(path, n = 1L, warn = FALSE, encoding = "UTF-8")
  
  if (length(first) == 0L) {
    return(",")
  }
  
  count_char <- function(ch) {
    length(regmatches(first, gregexpr(ch, first, fixed = TRUE))[[1L]])
  }
  
  counts <- c(
    "," = count_char(","),
    ";" = count_char(";"),
    "\t" = count_char("\t")
  )
  
  names(counts)[which.max(counts)]
}

read_records <- function(path) {
  readr::read_delim(
    path,
    delim = guess_delim(path),
    show_col_types = FALSE,
    guess_max = 100000,
    progress = FALSE,
    name_repair = "unique",
    locale = readr::locale(encoding = "UTF-8")
  )
}

# First column whose name equals one of the candidates (case-insensitive);
# otherwise the first that contains one. NULL when nothing matches.
guess_col <- function(cols, candidates) {
  low <- tolower(cols)
  
  for (cand in tolower(candidates)) {
    hit <- which(low == cand)
    if (length(hit) > 0L) return(cols[hit[1L]])
  }
  
  for (cand in tolower(candidates)) {
    hit <- which(grepl(cand, low, fixed = TRUE))
    if (length(hit) > 0L) return(cols[hit[1L]])
  }
  
  NULL
}

# Nested settings list -> two-column table (for the "settings used" download).
flatten_cfg <- function(cfg) {
  out <- list()
  
  walk <- function(x, prefix) {
    if (is.list(x)) {
      for (n in names(x)) {
        walk(x[[n]], if (nzchar(prefix)) paste0(prefix, ".", n) else n)
      }
    } else {
      out[[prefix]] <<- paste(as.character(x), collapse = ", ")
    }
  }
  
  walk(cfg, "")
  
  tibble::tibble(
    parameter = names(out),
    value = unlist(out, use.names = FALSE)
  )
}



# ---- Helpers copied from the original script ----------------------------------

combine_model_text <- function(...) {
  parts <- unlist(
    list(...),
    recursive = TRUE,
    use.names = FALSE
  )
  
  parts <- as.character(parts)
  parts <- parts[!is.na(parts)]
  parts <- stringr::str_squish(parts)
  parts <- parts[nzchar(parts)]
  
  paste(
    parts,
    collapse = ". "
  )
}

normalize_rows <- function(x) {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  
  norms <- sqrt(
    rowSums(x^2)
  )
  
  if (any(!is.finite(norms)) || any(norms == 0)) {
    stop(
      "At least one embedding has a zero or non-finite vector norm."
    )
  }
  
  sweep(
    x,
    MARGIN = 1L,
    STATS = norms,
    FUN = "/"
  )
}

count_content_tokens <- function(
    attention_mask,
    special_tokens_mask
) {
  if (
    is.matrix(attention_mask) &&
    is.matrix(special_tokens_mask)
  ) {
    return(
      as.integer(
        rowSums(
          attention_mask *
            (1L - special_tokens_mask)
        )
      )
    )
  }
  
  vapply(
    seq_along(attention_mask),
    function(i) {
      attention <- as.integer(
        attention_mask[[i]]
      )
      
      special <- as.integer(
        special_tokens_mask[[i]]
      )
      
      sum(
        attention == 1L &
          special == 0L
      )
    },
    integer(1)
  )
}


embed_documents_standard <- function(
    texts,
    model,
    batch_size
) {
  cat(
    "\nEncoding",
    length(texts),
    "documents without chunking.\n"
  )
  
  embeddings <- model$encode(
    r_to_py(as.list(texts)),
    batch_size = as.integer(batch_size),
    show_progress_bar = TRUE,
    normalize_embeddings = TRUE,
    convert_to_numpy = TRUE
  )
  
  if (is_py_object(embeddings)) {
    embeddings <- py_to_r(embeddings)
  }
  
  embeddings <- as.matrix(embeddings)
  storage.mode(embeddings) <- "double"
  
  if (nrow(embeddings) != length(texts)) {
    stop(
      "Embedding row count (",
      nrow(embeddings),
      ") does not match documents (",
      length(texts),
      ")."
    )
  }
  
  if (
    anyNA(embeddings) ||
    any(!is.finite(embeddings))
  ) {
    stop(
      "Standard document embeddings contain missing or non-finite values."
    )
  }
  
  list(
    embeddings = normalize_rows(
      embeddings
    ),
    chunks_per_document = rep(
      NA_integer_,
      length(texts)
    ),
    chunk_tokens_per_document = rep(
      NA_real_,
      length(texts)
    ),
    chunk_index = NULL,
    n_chunks_total = NA_integer_
  )
}

embed_documents_chunked <- function(
    texts,
    ids,
    model,
    tokenizer,
    max_length,
    stride,
    document_batch_n,
    embedding_batch_n,
    progress_fn = NULL
) {
  n_documents <- length(texts)
  
  document_embeddings <- NULL
  
  chunks_per_document <- integer(
    n_documents
  )
  
  chunk_tokens_per_document <- numeric(
    n_documents
  )
  
  chunk_index_parts <- list()
  chunk_index_counter <- 0L
  chunk_row_offset <- 0L
  
  cat(
    "\nChunking and embedding",
    n_documents,
    "documents.\n"
  )
  
  for (
    start in seq.int(
      from = 1L,
      to = n_documents,
      by = document_batch_n
    )
  ) {
    stop_row <- min(
      start + document_batch_n - 1L,
      n_documents
    )
    
    document_rows <- start:stop_row
    
    encoded <- tokenizer(
      r_to_py(
        as.list(
          texts[document_rows]
        )
      ),
      truncation = TRUE,
      max_length = as.integer(
        max_length
      ),
      stride = as.integer(
        stride
      ),
      return_overflowing_tokens = TRUE,
      return_attention_mask = TRUE,
      return_special_tokens_mask = TRUE,
      add_special_tokens = TRUE,
      padding = FALSE
    )
    
    local_owner <- as.integer(
      py_to_r(
        encoded[[
          "overflow_to_sample_mapping"
        ]]
      )
    ) + 1L
    
    global_owner <- document_rows[
      local_owner
    ]
    
    chunk_texts <- as.character(
      py_to_r(
        tokenizer$batch_decode(
          encoded[["input_ids"]],
          skip_special_tokens = TRUE,
          clean_up_tokenization_spaces = TRUE
        )
      )
    )
    
    attention_mask <- py_to_r(
      encoded[["attention_mask"]]
    )
    
    special_tokens_mask <- py_to_r(
      encoded[[
        "special_tokens_mask"
      ]]
    )
    
    chunk_token_count <- count_content_tokens(
      attention_mask,
      special_tokens_mask
    )
    
    if (
      length(chunk_texts) !=
      length(global_owner) ||
      length(global_owner) !=
      length(chunk_token_count)
    ) {
      stop(
        "Chunk metadata lengths do not agree for source rows ",
        start,
        "-",
        stop_row,
        "."
      )
    }
    
    if (any(chunk_token_count <= 0L)) {
      stop(
        "At least one generated chunk contains no content tokens."
      )
    }
    
    chunk_embeddings <- model$encode(
      r_to_py(
        as.list(chunk_texts)
      ),
      batch_size = as.integer(
        embedding_batch_n
      ),
      show_progress_bar = TRUE,
      normalize_embeddings = TRUE,
      convert_to_numpy = TRUE
    )
    
    if (
      is_py_object(
        chunk_embeddings
      )
    ) {
      chunk_embeddings <- py_to_r(
        chunk_embeddings
      )
    }
    
    chunk_embeddings <- as.matrix(
      chunk_embeddings
    )
    
    storage.mode(
      chunk_embeddings
    ) <- "double"
    
    if (
      nrow(chunk_embeddings) !=
      length(chunk_texts)
    ) {
      stop(
        "Chunk embedding rows do not match generated chunks."
      )
    }
    
    if (
      anyNA(chunk_embeddings) ||
      any(!is.finite(chunk_embeddings))
    ) {
      stop(
        "Chunk embeddings contain missing or non-finite values."
      )
    }
    
    if (is.null(document_embeddings)) {
      document_embeddings <- matrix(
        NA_real_,
        nrow = n_documents,
        ncol = ncol(
          chunk_embeddings
        )
      )
    }
    
    weighted_chunks <- sweep(
      chunk_embeddings,
      MARGIN = 1L,
      STATS = chunk_token_count,
      FUN = "*"
    )
    
    document_sums <- rowsum(
      weighted_chunks,
      group = global_owner,
      reorder = TRUE
    )
    
    document_weights <- rowsum(
      matrix(
        chunk_token_count,
        ncol = 1L
      ),
      group = global_owner,
      reorder = TRUE
    )
    
    owner_rows <- as.integer(
      rownames(
        document_sums
      )
    )
    
    document_batch_embeddings <- sweep(
      document_sums,
      MARGIN = 1L,
      STATS = as.numeric(
        document_weights[, 1L]
      ),
      FUN = "/"
    )
    
    document_batch_embeddings <-
      normalize_rows(
        document_batch_embeddings
      )
    
    document_embeddings[
      owner_rows,
    ] <- document_batch_embeddings
    
    chunk_counts_batch <- table(
      global_owner
    )
    
    chunks_per_document[
      as.integer(
        names(chunk_counts_batch)
      )
    ] <- as.integer(
      chunk_counts_batch
    )
    
    chunk_tokens_per_document[
      owner_rows
    ] <- as.numeric(
      document_weights[, 1L]
    )
    
    chunk_number_within_document <- ave(
      seq_along(global_owner),
      global_owner,
      FUN = seq_along
    )
    
    chunk_index_counter <-
      chunk_index_counter + 1L
    
    chunk_index_parts[[
      chunk_index_counter
    ]] <- tibble(
      chunk_row =
        chunk_row_offset +
        seq_along(global_owner),
      document_row =
        global_owner,
      doc_id =
        ids[global_owner],
      chunk_number =
        as.integer(
          chunk_number_within_document
        ),
      content_token_count =
        as.integer(
          chunk_token_count
        )
    )
    
    chunk_row_offset <-
      chunk_row_offset +
      length(global_owner)
    
    cat(
      sprintf(
        paste0(
          "Processed documents %d-%d: ",
          "%d chunks; cumulative chunks: %d\n"
        ),
        start,
        stop_row,
        length(global_owner),
        chunk_row_offset
      )
    )
    
    if (is.function(progress_fn)) {
      progress_fn(stop_row, n_documents)
    }
    
    rm(
      encoded,
      chunk_texts,
      attention_mask,
      special_tokens_mask,
      chunk_embeddings,
      weighted_chunks,
      document_sums,
      document_weights,
      document_batch_embeddings
    )
    
    invisible(
      gc(verbose = FALSE)
    )
  }
  
  if (is.null(document_embeddings)) {
    stop(
      "No document embeddings were generated."
    )
  }
  
  if (
    anyNA(document_embeddings) ||
    any(!is.finite(document_embeddings))
  ) {
    stop(
      "At least one document did not receive a valid aggregated embedding."
    )
  }
  
  if (any(chunks_per_document == 0L)) {
    stop(
      "At least one document did not receive any chunks."
    )
  }
  
  list(
    embeddings =
      normalize_rows(
        document_embeddings
      ),
    chunks_per_document =
      chunks_per_document,
    chunk_tokens_per_document =
      chunk_tokens_per_document,
    chunk_index =
      bind_rows(
        chunk_index_parts
      ),
    n_chunks_total =
      chunk_row_offset
  )
}

escape_html <- function(x) {
  x <- gsub(
    "&",
    "&amp;",
    x,
    fixed = TRUE
  )
  
  x <- gsub(
    "<",
    "&lt;",
    x,
    fixed = TRUE
  )
  
  x <- gsub(
    ">",
    "&gt;",
    x,
    fixed = TRUE
  )
  
  x
}

wrap_hover_text <- function(
    x,
    width = 90L
) {
  x[is.na(x)] <- ""
  
  vapply(
    x,
    function(value) {
      paste(
        strwrap(
          value,
          width = width
        ),
        collapse = "<br>"
      )
    },
    character(1)
  )
}

hsl_to_hex <- function(
    h,
    s,
    l = 62
) {
  s <- s / 100
  l <- l / 100
  
  c_value <- (
    1 - abs(2 * l - 1)
  ) * s
  
  x_value <- c_value * (
    1 - abs((h / 60) %% 2 - 1)
  )
  
  m <- l - c_value / 2
  
  if (h < 60) {
    r <- c_value
    g <- x_value
    b <- 0
  } else if (h < 120) {
    r <- x_value
    g <- c_value
    b <- 0
  } else if (h < 180) {
    r <- 0
    g <- c_value
    b <- x_value
  } else if (h < 240) {
    r <- 0
    g <- x_value
    b <- c_value
  } else if (h < 300) {
    r <- x_value
    g <- 0
    b <- c_value
  } else {
    r <- c_value
    g <- 0
    b <- x_value
  }
  
  grDevices::rgb(
    r + m,
    g + m,
    b + m
  )
}

nudge_labels <- function(
    centroids,
    min_dist = 1.2,
    iterations = 200L,
    max_move = 0.5
) {
  xy <- as.matrix(
    centroids[
      ,
      c("cx", "cy")
    ]
  )
  
  xy_original <- xy
  
  if (nrow(xy) < 2L) {
    return(centroids)
  }
  
  for (
    iteration in seq_len(
      iterations
    )
  ) {
    moved <- FALSE
    
    for (
      a in seq_len(
        nrow(xy) - 1L
      )
    ) {
      for (
        b in (a + 1L):nrow(xy)
      ) {
        dx <- xy[a, 1L] -
          xy[b, 1L]
        
        dy <- xy[a, 2L] -
          xy[b, 2L]
        
        distance <- sqrt(
          dx^2 + dy^2
        )
        
        if (
          distance < min_dist &&
          distance > 0
        ) {
          push <- (
            min_dist -
              distance
          ) / 2
          
          angle <- atan2(
            dy,
            dx
          )
          
          xy[a, 1L] <-
            xy[a, 1L] +
            cos(angle) * push
          
          xy[a, 2L] <-
            xy[a, 2L] +
            sin(angle) * push
          
          xy[b, 1L] <-
            xy[b, 1L] -
            cos(angle) * push
          
          xy[b, 2L] <-
            xy[b, 2L] -
            sin(angle) * push
          
          moved <- TRUE
        }
      }
    }
    
    for (
      k in seq_len(
        nrow(xy)
      )
    ) {
      dx_move <- xy[k, 1L] -
        xy_original[k, 1L]
      
      dy_move <- xy[k, 2L] -
        xy_original[k, 2L]
      
      movement <- sqrt(
        dx_move^2 +
          dy_move^2
      )
      
      if (movement > max_move) {
        scale_factor <-
          max_move /
          movement
        
        xy[k, 1L] <-
          xy_original[k, 1L] +
          dx_move *
          scale_factor
        
        xy[k, 2L] <-
          xy_original[k, 2L] +
          dy_move *
          scale_factor
      }
    }
    
    if (!moved) {
      break
    }
  }
  
  centroids$cx <- xy[, 1L]
  centroids$cy <- xy[, 2L]
  
  centroids
}

make_topic_label <- function(
    terms,
    generic_terms = character(),
    max_terms = 3L
) {
  terms <- as.character(terms)
  terms <- terms[
    !is.na(terms) &
      nzchar(terms)
  ]
  
  if (length(terms) == 0L) {
    return("Unlabelled topic")
  }
  
  term_table <- tibble(
    term = terms,
    original_rank = seq_along(terms),
    n_words = stringr::str_count(terms, "\\s+") + 1L,
    is_generic = tolower(terms) %in% tolower(generic_terms)
  ) %>%
    arrange(
      is_generic,
      original_rank,
      desc(n_words)
    )
  
  selected <- character(0)
  
  for (term in term_table$term) {
    term_words <- unique(
      unlist(
        stringr::str_split(
          tolower(term),
          "\\s+"
        )
      )
    )
    
    redundant <- FALSE
    
    if (length(selected) > 0L) {
      redundant <- any(
        vapply(
          selected,
          function(existing) {
            existing_words <- unique(
              unlist(
                stringr::str_split(
                  tolower(existing),
                  "\\s+"
                )
              )
            )
            
            overlap <- length(
              intersect(
                term_words,
                existing_words
              )
            )
            
            overlap >= min(
              length(term_words),
              length(existing_words)
            )
          },
          logical(1)
        )
      )
    }
    
    if (!redundant) {
      selected <- c(selected, term)
    }
    
    if (length(selected) >= max_terms) {
      break
    }
  }
  
  if (length(selected) == 0L) {
    selected <- terms[1L]
  }
  
  stringr::str_to_title(
    paste(
      selected,
      collapse = " · "
    )
  )
}

make_short_topic_label <- function(
    label,
    max_parts = 2L
) {
  if (
    is.na(label) ||
    !nzchar(label) ||
    label == "Unclustered"
  ) {
    return("Unclustered")
  }
  
  parts <- stringr::str_split(
    label,
    "\\s*·\\s*"
  )[[1L]]
  
  parts <- parts[nzchar(parts)]
  
  paste(
    head(parts, max_parts),
    collapse = " · "
  )
}

# Extract an OpenAlex work ID (e.g. "W2741809807") from a vector that contains
# either full OpenAlex URLs (https://openalex.org/W...) or bare IDs (W...).
# Cells that are not a work ID return NA.
extract_openalex_work_id <- function(x) {
  x <- stringr::str_squish(as.character(x))
  x[is.na(x)] <- ""
  
  id <- stringr::str_match(
    x,
    stringr::regex(
      "^(?:https?://(?:www\\.)?openalex\\.org/(?:works/)?)?(W\\d+)$",
      ignore_case = TRUE
    )
  )[, 2L]
  
  toupper(id)
}


normalize_title_key <- function(x) {
  x <- stringi::stri_trans_general(
    tolower(as.character(x)),
    "Latin-ASCII"
  )
  x <- stringr::str_replace_all(x, "[^a-z0-9]+", " ")
  stringr::str_squish(x)
}

# Returns a work ID ("W123..."), NA_character_ if no exact title match,
# or NULL if the request itself failed (so it is not cached as "no match").
lookup_openalex_id_by_title <- function(title, year = NA_integer_, mailto = "") {
  query_title <- stringr::str_squish(
    stringr::str_replace_all(title, "[,|:\"]", " ")
  )
  
  if (nchar(query_title) < 10L) {
    return(NA_character_)
  }
  
  url <- paste0(
    "https://api.openalex.org/works?filter=title.search:",
    utils::URLencode(query_title, reserved = TRUE),
    "&select=id,title,publication_year&per-page=10",
    if (nzchar(mailto)) {
      paste0("&mailto=", utils::URLencode(mailto, reserved = TRUE))
    } else {
      ""
    }
  )
  
  res <- tryCatch(
    jsonlite::fromJSON(url),
    error = function(e) NULL
  )
  
  if (is.null(res)) {
    return(NULL)
  }
  
  if (is.null(res$results) || NROW(res$results) == 0L) {
    return(NA_character_)
  }
  
  candidates <- res$results
  
  hit <- which(
    normalize_title_key(candidates$title) == normalize_title_key(title)
  )
  
  if (length(hit) == 0L) {
    return(NA_character_)
  }
  
  if (!is.na(year) && length(hit) > 1L) {
    same_year <- which(candidates$publication_year[hit] == year)
    
    if (length(same_year) > 0L) {
      hit <- hit[same_year]
    }
  }
  
  sub("^https?://openalex\\.org/", "", candidates$id[hit[1L]])
}


# ==============================================================================
# READING FILES FROM DIFFERENT DATABASES
# ------------------------------------------------------------------------------
# Every file is read, its columns are matched to a common set of fields
# (Title, Abstract, Year, ...), and all files are stacked into one table.
# Papers found in more than one file (same DOI, or same title) are merged into
# one row that keeps the most complete information from each copy.
#
# Supported: CSV / TSV / tab-delimited text (Scopus, OpenAlex, Dimensions, Lens,
# Embase, Zotero, LILACS/BVS, Web of Science tab-delimited, PubMed CSV ...),
# Excel (.xlsx, needs the 'readxl' package), RIS (.ris, from almost any
# database or reference manager), PubMed / MEDLINE format (.txt / .nbib) and
# Web of Science plain text (.txt).
# ==============================================================================

# Standard fields and the column names (or tags) that can hold them, in order of
# preference. Names are compared after lower-casing and turning every
# non-letter/number into a space, so "Publication_Year" matches "publication year".
FIELD_SYNONYMS <- list(
  Title = c("title", "article title", "document title", "display name",
            "primary title", "ti", "t1", "item title"),
  Abstract = c("abstract", "abstract note", "abstracts", "ab", "n2", "summary"),
  Year = c("year", "publication year", "pubyear", "pub year", "year published",
           "py", "y1", "publication date", "date of publication", "dp", "date",
           "da", "create date"),
  Citations = c("cited by", "cited by count", "citation count", "citations",
                "times cited", "times cited all databases", "z9", "tc",
                "scholarly citation count", "citing works count",
                "citation counts"),
  Authors = c("authors", "author", "author full names", "author names",
              "authors full names", "author s", "authorships author display name",
              "au", "af", "fau", "a1", "creators"),
  DOI = c("doi", "di", "do", "digital object identifier"),
  PMID = c("pmid", "pubmed id", "pubmed", "pm"),
  Keywords = c("author keywords", "keywords", "keyword", "de", "kw", "ot",
               "index keywords", "mesh terms", "mh", "descriptors", "manual tags",
               "subject terms", "descriptor", "descriptors", "keywords display name",
               "concepts display name"),
  Journal = c("source title", "journal", "journal title", "journal book",
              "publication title", "primary location source display name",
              "so", "jt", "jo", "t2", "ta"),
  `Document type` = c("document type", "dt", "publication type", "type",
                      "item type", "work type", "pt", "ty"),
  Language = c("language", "language of original document", "la", "lang"),
  Country = c("authorships countries", "country", "countries",
              "country of research organization",
              "country of standardized research organization"),
  `Open access` = c("open access", "open access status", "oa", "is oa",
                    "open access is oa", "open access oa status", "oa status"),
  Domain = c("domain", "primary topic domain display name"),
  Field = c("field", "primary topic field display name"),
  `Study design` = c("study design")
)

STANDARD_FIELDS <- c(names(FIELD_SYNONYMS), "OpenAlex ID")

# Fields a user can correct by hand for each file (the others are automatic).
EDITABLE_FIELDS <- c("Title", "Abstract", "Year", "Citations", "Authors", "DOI")

norm_name <- function(x) {
  x <- as.character(x)
  x <- tryCatch(gsub("\ufeff", "", x, fixed = TRUE), error = function(e) x)
  x <- tolower(x)
  x <- gsub("\\([^)]*\\)", " ", x)          # "UT (Unique WOS ID)" -> "ut"
  x <- gsub("[^a-z0-9]+", " ", x)
  trimws(gsub("\\s+", " ", x))
}

# For each standard field, the name of the column in `cols` that holds it ("" = none).
detect_fields <- function(cols) {
  low <- norm_name(cols)
  vapply(
    FIELD_SYNONYMS,
    function(cands) {
      for (cand in cands) {
        hit <- which(low == cand)
        if (length(hit) > 0L) return(cols[hit[1L]])
      }
      ""
    },
    character(1)
  )
}

# ---- Low-level readers -----------------------------------------------------------

# Returns the lines of a text file as UTF-8, whatever its encoding (Web of
# Science and some Windows exports are UTF-16 or Latin-1).
read_text_lines <- function(path) {
  raw <- readBin(path, "raw", n = file.info(path)$size)

  if (length(raw) >= 2L && raw[1L] == as.raw(0xff) && raw[2L] == as.raw(0xfe)) {
    txt <- iconv(list(raw[-(1:2)]), from = "UTF-16LE", to = "UTF-8")
  } else if (length(raw) >= 2L && raw[1L] == as.raw(0xfe) && raw[2L] == as.raw(0xff)) {
    txt <- iconv(list(raw[-(1:2)]), from = "UTF-16BE", to = "UTF-8")
  } else {
    if (length(raw) >= 3L && all(raw[1:3] == as.raw(c(0xef, 0xbb, 0xbf)))) {
      raw <- raw[-(1:3)]
    }
    txt <- rawToChar(raw)
    Encoding(txt) <- "UTF-8"
    if (!validUTF8(txt)) txt <- iconv(txt, from = "latin1", to = "UTF-8")
  }

  txt <- gsub("\r\n?", "\n", txt)
  strsplit(txt, "\n", fixed = TRUE)[[1L]]
}

detect_file_format <- function(path, lines) {
  ext <- tolower(tools::file_ext(path))
  if (ext %in% c("xlsx", "xls")) return("excel")

  head_lines <- utils::head(lines[nzchar(trimws(lines))], 60L)

  if (any(grepl("^TY  - ", head_lines))) return("ris")
  if (any(grepl("^PMID- ", head_lines))) return("medline")
  if (length(head_lines) > 0L && grepl("^FN ", head_lines[1L]) ||
      (any(grepl("^PT [A-Z]$", head_lines)) && any(grepl("^TI ", head_lines)))) {
    return("wos_plain")
  }
  "delimited"
}

# Tagged formats (RIS, MEDLINE, Web of Science plain text) -> one row per record.
parse_tagged <- function(lines, format) {
  # Tags whose repeated values are separate items (joined with "; ").
  multi_tags <- c("AU", "A1", "A2", "AF", "FAU", "KW", "DE", "ID", "OT", "MH",
                  "PT", "C1", "AD", "LA", "AID", "LID", "SN", "IS")

  tag_re <- switch(
    format,
    ris = "^([A-Z][A-Z0-9])  - ?(.*)$",
    medline = "^([A-Z][A-Z0-9]{1,3}) *- (.*)$",
    wos_plain = "^([A-Z][A-Z0-9]) (.*)$"
  )

  records <- list()
  cur <- list()
  last_tag <- NULL

  flush <- function() {
    if (length(cur) > 0L) {
      records[[length(records) + 1L]] <<- vapply(
        names(cur),
        function(tag) {
          v <- cur[[tag]]
          paste(v, collapse = if (tag %in% multi_tags) "; " else " ")
        },
        character(1)
      )
    }
    cur <<- list()
    last_tag <<- NULL
  }

  for (line in lines) {
    if (format == "medline" && !nzchar(trimws(line))) {
      flush()
      next
    }

    m <- regmatches(line, regexec(tag_re, line))[[1L]]

    if (length(m) == 3L) {
      tag <- m[2L]
      val <- trimws(m[3L])

      if (tag == "ER") { flush(); next }
      if (format == "wos_plain" && tag %in% c("FN", "VR", "EF")) next
      if (format == "medline" && tag == "PMID" && length(cur) > 0L) flush()

      cur[[tag]] <- c(cur[[tag]], val)
      last_tag <- tag
    } else if (!is.null(last_tag) && nzchar(trimws(line))) {
      # Continuation line: part of the previous value (or, in Web of Science,
      # the next item of a multi-valued tag such as AU).
      n_val <- length(cur[[last_tag]])
      piece <- trimws(line)

      if (format == "wos_plain" && last_tag %in% multi_tags) {
        cur[[last_tag]] <- c(cur[[last_tag]], piece)
      } else {
        cur[[last_tag]][n_val] <- paste(cur[[last_tag]][n_val], piece)
      }
    }
  }
  flush()

  if (length(records) == 0L) {
    return(tibble::tibble())
  }

  df <- dplyr::bind_rows(lapply(records, function(r) as.list(r)))

  # MEDLINE keeps the DOI inside AID / LID ("10.1000/xyz [doi]").
  if (format == "medline") {
    doi_src <- paste(df[["AID"]] %||% "", df[["LID"]] %||% "")
    df$DO <- stringr::str_match(doi_src, "(10\\.[^ ;]+) \\[doi\\]")[, 2L]
  }

  df
}

read_delimited_file <- function(path, lines) {
  read_once <- function(skip) {
    first <- lines[skip + 1L]
    counts <- c(
      "," = lengths(regmatches(first, gregexpr(",", first, fixed = TRUE))),
      ";" = lengths(regmatches(first, gregexpr(";", first, fixed = TRUE))),
      "\t" = lengths(regmatches(first, gregexpr("\t", first, fixed = TRUE)))
    )
    delim <- names(counts)[which.max(counts)]

    readr::read_delim(
      I(paste(if (skip > 0L) lines[-seq_len(skip)] else lines, collapse = "\n")),
      delim = delim,
      col_types = readr::cols(.default = readr::col_character()),
      guess_max = 100000,
      progress = FALSE,
      name_repair = "unique",
      quote = "\"",
      trim_ws = TRUE,
      na = c("", "NA", "N/A", "null", "NULL")
    )
  }

  df <- suppressWarnings(read_once(0L))

  # Some exports (e.g. Dimensions) start with a note line above the header.
  if (!nzchar(detect_fields(names(df))[["Title"]]) && length(lines) > 2L) {
    df2 <- tryCatch(suppressWarnings(read_once(1L)), error = function(e) NULL)
    if (!is.null(df2) && nzchar(detect_fields(names(df2))[["Title"]])) df <- df2
  }

  df
}

SUPPORTED_EXT <- c("csv", "tsv", "txt", "ris", "nbib", "xlsx", "xls")

# Replaces .zip and .gz files by the files inside them.
expand_compressed <- function(paths, names) {
  out_p <- character()
  out_n <- character()
  for (i in seq_along(paths)) {
    ext <- tolower(tools::file_ext(names[i]))
    if (ext == "zip") {
      dir <- tempfile("unzipped_")
      dir.create(dir)
      inner <- utils::unzip(paths[i], exdir = dir)
      inner <- inner[!grepl("__MACOSX|/\\.", inner) &
                       tolower(tools::file_ext(inner)) %in% SUPPORTED_EXT]
      if (length(inner) == 0L) {
        out_p <- c(out_p, NA_character_)
        out_n <- c(out_n, names[i])
      } else {
        out_p <- c(out_p, inner)
        out_n <- c(out_n, basename(inner))
      }
    } else if (ext == "gz") {
      inner_name <- sub("\\.gz$", "", names[i], ignore.case = TRUE)
      dest_dir <- tempfile("gunzip_")
      dir.create(dest_dir)
      dest <- file.path(dest_dir, inner_name)
      in_con <- gzfile(paths[i], "rb")
      out_con <- file(dest, "wb")
      repeat {
        chunk <- readBin(in_con, "raw", 1e7)
        if (length(chunk) == 0L) break
        writeBin(chunk, out_con)
      }
      close(in_con)
      close(out_con)
      out_p <- c(out_p, dest)
      out_n <- c(out_n, inner_name)
    } else {
      out_p <- c(out_p, paths[i])
      out_n <- c(out_n, names[i])
    }
  }
  list(paths = out_p, names = out_n)
}

# In GitHub Codespaces, files dragged into the editor's file list can be used
# directly: there is no upload size limit that way.
WORKSPACE_DIR <- local({
  d <- Sys.getenv("TOPIC_MAP_FILES_DIR", Sys.getenv("CODESPACE_VSCODE_FOLDER", ""))
  if (!nzchar(d) && dir.exists("/workspaces")) {
    cand <- list.dirs("/workspaces", recursive = FALSE)
    cand <- cand[!grepl("/\\.", cand)]
    if (length(cand) > 0L) d <- cand[1L]
  }
  if (nzchar(d) && dir.exists(d)) normalizePath(d) else ""
})

list_workspace_files <- function() {
  if (!nzchar(WORKSPACE_DIR)) return(character())
  f <- list.files(WORKSPACE_DIR, recursive = TRUE, full.names = TRUE)
  f <- f[!grepl("/\\.(git|devcontainer|github)/", f)]
  f <- f[tolower(tools::file_ext(f)) %in% c(SUPPORTED_EXT, "zip", "gz")]
  stats::setNames(f, substring(f, nchar(WORKSPACE_DIR) + 2L))
}

# `name` is the original file name (Shiny stores uploads under a temporary name).
read_any_file <- function(path, name = path) {
  if (is.na(path)) {
    stop("No CSV, RIS or text file was found inside this zip file.")
  }
  ext <- tolower(tools::file_ext(name))

  if (ext %in% c("xlsx", "xls")) {
    if (!requireNamespace("readxl", quietly = TRUE)) {
      stop("Reading Excel files needs the 'readxl' package: install.packages(\"readxl\"). Or save the file as CSV.")
    }
    df <- readxl::read_excel(path, col_types = "text", .name_repair = "unique")
    return(list(data = df, format = "excel"))
  }

  lines <- read_text_lines(path)
  format <- detect_file_format(name, lines)

  df <- if (format == "delimited") {
    read_delimited_file(path, lines)
  } else {
    parse_tagged(lines, format)
  }

  list(data = tibble::as_tibble(df), format = format)
}

# ---- Which database did a file come from? ----------------------------------------

guess_database <- function(df, format, file_name) {
  low <- norm_name(names(df))
  has <- function(...) any(c(...) %in% low)
  values_match <- function(pattern) {
    any(vapply(
      utils::head(df, 50L),
      function(col) any(grepl(pattern, as.character(col), ignore.case = TRUE)),
      logical(1)
    ))
  }

  if (format == "medline") return("PubMed")
  if (has("database")) {
    db <- df[[which(low == "database")[1L]]]
    db <- db[!is.na(db) & nzchar(db)]
    if (length(db) > 0L) return(names(sort(table(db), decreasing = TRUE))[1L])
  }
  if (format == "wos_plain") return("Web of Science")
  if (has("eid") || (has("source") && values_match("^scopus$"))) return("Scopus")
  if (has("ut", "ut unique wos id", "unique wos id") ||
      (has("pt") && has("ti") && has("so"))) return("Web of Science")
  if (has("lens id")) return("Lens")
  if (has("dimensions url", "publication id") && values_match("^pub\\.")) return("Dimensions")
  if (has("embase accession id", "embase link")) return("Embase")
  if (has("abstract note") && has("item type")) return("Zotero")
  if (has("pmid") && has("create date")) return("PubMed")
  if (values_match("openalex\\.org/W") || has("cited by count", "display name")) return("OpenAlex")
  if (format == "ris" && values_match("pubmed")) return("PubMed")

  tools::file_path_sans_ext(basename(file_name))
}

# ---- One file -> standard columns -------------------------------------------------

first_year <- function(x) {
  as.integer(stringr::str_extract(as.character(x), "(1[89]|20)\\d{2}"))
}

clean_doi <- function(x) {
  x <- stringr::str_squish(as.character(x))
  x <- stringr::str_remove(x, stringr::regex("^(https?://(dx\\.)?doi\\.org/|doi:\\s*)", ignore_case = TRUE))
  x <- stringr::str_extract(x, "10\\.\\S+")
  tolower(sub("[.;,]+$", "", x))
}

RIS_TYPES <- c(
  JOUR = "Journal article", JFULL = "Journal article", EJOUR = "Journal article",
  CONF = "Conference paper", CPAPER = "Conference paper", BOOK = "Book",
  CHAP = "Book chapter", THES = "Thesis", RPRT = "Report", GEN = "Other",
  ELEC = "Web page", NEWS = "News article", MGZN = "Magazine article"
)

# `fields`: named character vector, standard field -> column in df ("" = none).
harmonise_records <- function(df, fields, database, file_name, format = "delimited") {
  n <- nrow(df)

  get <- function(field) {
    col <- fields[[field]] %||% ""
    if (!nzchar(col) || !(col %in% names(df))) return(rep(NA_character_, n))
    x <- stringr::str_squish(as.character(df[[col]]))
    x[!nzchar(x)] <- NA_character_
    x
  }

  out <- tibble::tibble(
    Database = rep(database, n),
    File = rep(basename(file_name), n),
    Title = get("Title"),
    Abstract = get("Abstract"),
    Year = first_year(get("Year")),
    Citations = suppressWarnings(as.numeric(gsub("[^0-9.]", "", get("Citations")))),
    Authors = get("Authors"),
    DOI = clean_doi(get("DOI")),
    PMID = stringr::str_extract(get("PMID"), "\\d+"),
    Keywords = get("Keywords"),
    Journal = get("Journal"),
    `Document type` = get("Document type"),
    Language = get("Language"),
    Country = get("Country"),
    `Open access` = get("Open access"),
    Domain = get("Domain"),
    Field = get("Field"),
    `Study design` = get("Study design")
  )

  # Web of Science one-letter types
  wos_types <- c(J = "Journal article", B = "Book", S = "Book in series", P = "Patent")
  if (all(out$`Document type` %in% c(names(wos_types), NA))) {
    hit <- !is.na(out$`Document type`)
    out$`Document type`[hit] <- unname(wos_types[out$`Document type`[hit]])
  }
  
  # Readable RIS types ("JOUR" -> "Journal article")
  if (format == "ris") {
    hit <- out$`Document type` %in% names(RIS_TYPES)
    out$`Document type`[hit] <- unname(RIS_TYPES[out$`Document type`[hit]])
  }

  # Abstracts that are only placeholders count as missing
  out$Abstract[grepl("^\\[?no abstract", out$Abstract, ignore.case = TRUE)] <- NA_character_

  # OpenAlex work IDs: any column whose values look like W123... or openalex.org/W...
  oa_counts <- vapply(df, function(col) sum(!is.na(extract_openalex_work_id(col))), integer(1))
  out$`OpenAlex ID` <- if (length(oa_counts) > 0L && max(oa_counts) > 0L) {
    extract_openalex_work_id(df[[names(oa_counts)[which.max(oa_counts)]]])
  } else {
    NA_character_
  }

  # A row needs at least a title or an abstract
  out[!(is.na(out$Title) & is.na(out$Abstract)), , drop = FALSE]
}

# ---- Several files -> one table, duplicates merged --------------------------------

merge_records <- function(tables) {
  all <- dplyr::bind_rows(tables)
  n <- nrow(all)

  if (n == 0L) {
    return(list(records = all, n_before = 0L, n_merged = 0L))
  }

  title_key <- normalize_title_key(all$Title %||% "")
  title_key[is.na(title_key)] <- ""

  # Long titles are matched on their own; short ones also need the same year.
  t_key <- ifelse(
    nchar(title_key) >= 40L, title_key,
    ifelse(nchar(title_key) >= 10L & !is.na(all$Year), paste(title_key, all$Year), "")
  )
  d_key <- ifelse(is.na(all$DOI), "", all$DOI)

  # Connected groups: records that share a DOI or a title key are one paper.
  group <- seq_len(n)
  repeat {
    before <- group
    for (k in list(d_key, t_key)) {
      ok <- nzchar(k)
      if (any(ok)) group[ok] <- stats::ave(group[ok], k[ok], FUN = min)
    }
    if (identical(group, before)) break
  }

  if (!anyDuplicated(group)) {
    return(list(records = all, n_before = n, n_merged = 0L))
  }

  # Within a group, the most complete record comes first.
  filled <- rowSums(!is.na(all))
  ord <- order(group, -filled)
  all <- all[ord, , drop = FALSE]
  group <- group[ord]

  first_rows <- !duplicated(group)
  merged <- all[first_rows, , drop = FALSE]
  slot <- match(group, group[first_rows])

  for (col in setdiff(names(all), c("Database", "File", "Citations"))) {
    v <- all[[col]]
    ok <- which(!is.na(v) & (if (is.character(v)) nzchar(v) else TRUE))
    first_ok <- ok[!duplicated(group[ok])]
    merged[[col]][slot[first_ok]] <- v[first_ok]
  }

  # Citation counts differ between databases: keep the highest.
  cit <- suppressWarnings(tapply(all$Citations, slot, function(x) {
    if (all(is.na(x))) NA_real_ else max(x, na.rm = TRUE)
  }))
  merged$Citations <- as.numeric(cit[as.character(seq_len(nrow(merged)))])

  join_unique <- function(x) paste(sort(unique(x[!is.na(x)])), collapse = "; ")
  merged$Database <- unname(tapply(all$Database, slot, join_unique)[as.character(seq_len(nrow(merged)))])
  merged$File <- unname(tapply(all$File, slot, join_unique)[as.character(seq_len(nrow(merged)))])

  list(records = merged, n_before = n, n_merged = n - nrow(merged))
}


# ==============================================================================
# PIPELINE STAGES (called by the server)
# ==============================================================================

# Recommended maximum sequence length per model (tokens). Unknown models use 256.
MODEL_MAX_LEN <- c(
  "sentence-transformers/all-MiniLM-L6-v2" = 256L,
  "sentence-transformers/all-MiniLM-L12-v2" = 256L,
  "sentence-transformers/all-mpnet-base-v2" = 384L,
  "BAAI/bge-small-en-v1.5" = 512L,
  "BAAI/bge-base-en-v1.5" = 512L,
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" = 128L,
  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2" = 128L,
  "sentence-transformers/allenai-specter" = 512L,
  "NeuML/pubmedbert-base-embeddings" = 512L
)

recommended_max_len <- function(model_id) {
  if (model_id %in% names(MODEL_MAX_LEN)) {
    unname(MODEL_MAX_LEN[[model_id]])
  } else {
    256L
  }
}

# One Python embedding model is kept in memory at a time.
.model_cache <- new.env(parent = emptyenv())

get_st_model <- function(model_id, max_length) {
  key <- paste(model_id, max_length, sep = "|")
  
  if (!is.null(.model_cache[["key"]]) && identical(.model_cache[["key"]], key)) {
    return(.model_cache[["model"]])
  }
  
  st <- reticulate::import("sentence_transformers")
  model <- st$SentenceTransformer(model_id)
  
  reticulate::py_set_attr(
    model,
    "max_seq_length",
    as.integer(max_length)
  )
  
  .model_cache[["key"]] <- key
  .model_cache[["model"]] <- model
  
  model
}

# ---- 1. Data preparation --------------------------------------------------------

prepare_dataset <- function(records_raw, colmap, cfg, log = function(...) NULL) {
  n <- nrow(records_raw)
  
  has_col <- function(col) {
    !is.null(col) && length(col) == 1L && !is.na(col) &&
      nzchar(col) && col %in% names(records_raw)
  }
  
  pull_chr <- function(col) {
    if (!has_col(col)) return(rep("", n))
    x <- as.character(records_raw[[col]])
    x[is.na(x)] <- ""
    x
  }
  
  titles <- stringr::str_squish(pull_chr(colmap$title))
  abstracts <- stringr::str_squish(pull_chr(colmap$abstract))
  keywords <- pull_chr(colmap$keywords)
  countries <- pull_chr(colmap$country)
  authors <- pull_chr(colmap$author)
  
  cited_by <- if (has_col(colmap$citations)) {
    suppressWarnings(as.numeric(records_raw[[colmap$citations]]))
  } else {
    rep(NA_real_, n)
  }
  
  years <- if (has_col(colmap$year)) {
    suppressWarnings(as.integer(records_raw[[colmap$year]]))
  } else {
    rep(NA_integer_, n)
  }
  
  texts <- vapply(
    seq_len(n),
    function(i) combine_model_text(titles[i], abstracts[i]),
    character(1)
  )
  texts <- stringr::str_squish(texts)
  texts[!nzchar(texts)] <- "[No text available]"
  
  # DOI -> URL
  doi_clean <- pull_chr(colmap$doi)
  doi_clean <- stringr::str_squish(
    stringr::str_remove(
      doi_clean,
      stringr::regex("^https?://(dx\\.)?doi\\.org/", ignore_case = TRUE)
    )
  )
  doi_url <- ifelse(nzchar(doi_clean), paste0("https://doi.org/", doi_clean), "")
  
  # OpenAlex work ID: scan every column for values that look like W123...
  match_counts <- vapply(
    names(records_raw),
    function(column_name) {
      sum(!is.na(extract_openalex_work_id(records_raw[[column_name]])))
    },
    integer(1)
  )
  
  if (length(match_counts) > 0L && max(match_counts) > 0L) {
    id_col <- names(match_counts)[which.max(match_counts)]
    openalex_work_id <- extract_openalex_work_id(records_raw[[id_col]])
    log(sprintf(
      "OpenAlex ID column detected: '%s' (%d of %d papers).",
      id_col, max(match_counts), n
    ))
  } else {
    openalex_work_id <- rep(NA_character_, n)
    log("No OpenAlex ID column found in the file.")
  }
  
  # Optional: look up missing IDs by title through the OpenAlex API.
  if (isTRUE(cfg$resolve_openalex)) {
    rows_needing_id <- which(is.na(openalex_work_id) & nzchar(titles))
    
    if (length(rows_needing_id) > 0L) {
      dir.create(APP_CACHE_DIR, recursive = TRUE, showWarnings = FALSE)
      cache_file <- file.path(APP_CACHE_DIR, "openalex_title_lookup_cache.csv")
      
      lookup_keys <- paste(normalize_title_key(titles), years, sep = "|")
      
      lookup_cache <- if (file.exists(cache_file)) {
        readr::read_csv(
          cache_file,
          col_types = readr::cols(.default = readr::col_character()),
          show_col_types = FALSE
        )
      } else {
        tibble(key = character(), work_id = character())
      }
      
      rows_to_query <- rows_needing_id[
        !(lookup_keys[rows_needing_id] %in% lookup_cache$key)
      ]
      
      log(sprintf(
        "OpenAlex title look-up: %d papers to query (%d already cached).",
        length(rows_to_query),
        length(rows_needing_id) - length(rows_to_query)
      ))
      
      new_rows <- vector("list", length(rows_to_query))
      
      for (j in seq_along(rows_to_query)) {
        i <- rows_to_query[j]
        
        found_id <- lookup_openalex_id_by_title(
          title = titles[i],
          year = years[i],
          mailto = cfg$openalex_mailto %||% ""
        )
        
        if (!is.null(found_id)) {
          new_rows[[j]] <- tibble(
            key = lookup_keys[i],
            work_id = ifelse(is.na(found_id), "", found_id)
          )
        }
        
        Sys.sleep(0.12)
        
        if (j %% 50L == 0L || j == length(rows_to_query)) {
          setProgress(
            detail = sprintf("OpenAlex look-up %d / %d", j, length(rows_to_query))
          )
          lookup_cache <- bind_rows(lookup_cache, new_rows[seq_len(j)]) %>%
            distinct(key, .keep_all = TRUE)
          readr::write_csv(lookup_cache, cache_file)
        }
      }
      
      resolved <- lookup_cache$work_id[
        match(lookup_keys[rows_needing_id], lookup_cache$key)
      ]
      resolved[!is.na(resolved) & !nzchar(resolved)] <- NA_character_
      openalex_work_id[rows_needing_id] <- toupper(resolved)
    }
  }
  
  scholar_url <- ifelse(
    nzchar(titles),
    paste0(
      "https://scholar.google.com/scholar?q=",
      vapply(
        titles,
        function(x) utils::URLencode(x, reserved = TRUE),
        character(1),
        USE.NAMES = FALSE
      )
    ),
    ""
  )
  
  pmid <- stringr::str_extract(pull_chr(colmap$pmid), "\\d+")
  pubmed_url <- ifelse(
    !is.na(pmid),
    paste0("https://pubmed.ncbi.nlm.nih.gov/", pmid, "/"),
    ""
  )
  
  openalex_url <- ifelse(
    !is.na(openalex_work_id),
    paste0("https://openalex.org/", openalex_work_id),
    ifelse(
      nzchar(doi_url), doi_url,
      ifelse(nzchar(pubmed_url), pubmed_url, scholar_url)
    )
  )
  openalex_url[is.na(openalex_url)] <- ""
  
  log(sprintf(
    "Map links: %d OpenAlex pages, %d DOI links, %d PubMed pages, %d title-search fallbacks.",
    sum(grepl("openalex\\.org", openalex_url)),
    sum(grepl("doi\\.org", openalex_url)),
    sum(grepl("pubmed\\.ncbi", openalex_url)),
    sum(grepl("scholar\\.google", openalex_url))
  ))
  
  ids <- ifelse(
    nzchar(doi_url),
    doi_url,
    paste0("openalex_row_", seq_len(n))
  )
  duplicate_ids <- duplicated(ids) | duplicated(ids, fromLast = TRUE)
  ids[duplicate_ids] <- paste0("openalex_row_", which(duplicate_ids))
  
  list(
    n = n,
    ids = ids,
    titles = titles,
    abstracts = abstracts,
    keywords = keywords,
    cited_by = cited_by,
    years = years,
    countries = countries,
    authors = authors,
    openalex_urls = openalex_url,
    texts = texts
  )
}

# ---- 2. Stopwords ----------------------------------------------------------------

choose_stopwords <- function(texts, cfg, log = function(...) NULL) {
  languages <- rep("", length(texts))
  used <- character()
  
  if (isTRUE(cfg$stopwords_auto)) {
    if (requireNamespace("cld3", quietly = TRUE)) {
      detected <- cld3::detect_language(texts)
      detected[is.na(detected)] <- "und"
      languages <- detected
      
      dist <- table(detected)
      used <- names(dist[dist >= cfg$min_language_docs])
      
      log(
        "Detected languages: ",
        paste0(
          names(sort(dist, decreasing = TRUE))[seq_len(min(5L, length(dist)))],
          " (", as.integer(sort(dist, decreasing = TRUE))[seq_len(min(5L, length(dist)))], ")",
          collapse = ", "
        )
      )
    } else {
      log("Package 'cld3' is not installed: using the languages chosen by hand.")
    }
  }
  
  used <- union(used, as.character(cfg$stopword_langs))
  
  available <- stopwords::stopwords_getlanguages(source = "stopwords-iso")
  used <- intersect(used, available)
  
  sw <- unique(unlist(
    lapply(
      used,
      function(lang) stopwords::stopwords(language = lang, source = "stopwords-iso")
    ),
    use.names = FALSE
  ))
  
  extra <- tolower(trimws(as.character(cfg$extra_stopwords)))
  extra <- extra[nzchar(extra)]
  
  sw <- unique(c(as.character(sw), extra))
  
  log(sprintf(
    "Stopword dictionaries: %s (%d words in total).",
    if (length(used) > 0L) paste(used, collapse = ", ") else "none",
    length(sw)
  ))
  
  list(stopwords = sw, languages = languages, used = used)
}

# ---- 3. Embeddings ---------------------------------------------------------------

compute_embeddings <- function(data, cfg, log = function(...) NULL) {
  key <- make_hash(list(
    texts = data$texts,
    model = cfg$model_id,
    chunk = isTRUE(cfg$chunk),
    max_length = cfg$max_length,
    stride = if (isTRUE(cfg$chunk)) cfg$chunk_stride else NA,
    version = 2L
  ))
  
  cache_file <- file.path(APP_CACHE_DIR, paste0("emb_", key, ".rds"))
  
  if (file.exists(cache_file)) {
    cached <- tryCatch(readRDS(cache_file), error = function(e) NULL)
    
    if (!is.null(cached) && nrow(cached$embeddings) == data$n) {
      log("Embeddings loaded from the saved cache (same texts, model and settings).")
      return(list(result = cached, key = key, from_cache = TRUE))
    }
  }
  
  log(sprintf(
    "Loading embedding model '%s' (the first use downloads it from Hugging Face).",
    cfg$model_id
  ))
  
  model <- get_st_model(cfg$model_id, cfg$max_length)
  tokenizer <- model$tokenizer
  
  progress_fn <- function(done, total) {
    setProgress(detail = sprintf("embedding papers %d / %d", done, total))
  }
  
  result <- if (isTRUE(cfg$chunk)) {
    embed_documents_chunked(
      texts = data$texts,
      ids = data$ids,
      model = model,
      tokenizer = tokenizer,
      max_length = cfg$max_length,
      stride = cfg$chunk_stride,
      document_batch_n = cfg$document_batch_n,
      embedding_batch_n = cfg$embedding_batch_n,
      progress_fn = progress_fn
    )
  } else {
    embed_documents_standard(
      texts = data$texts,
      model = model,
      batch_size = cfg$embedding_batch_n
    )
  }
  
  if (nrow(result$embeddings) != data$n) {
    stop(
      "Embedding rows (", nrow(result$embeddings),
      ") do not match the number of papers (", data$n, ")."
    )
  }
  
  dir.create(APP_CACHE_DIR, recursive = TRUE, showWarnings = FALSE)
  tryCatch(
    saveRDS(result, cache_file, compress = FALSE),
    error = function(e) log("Could not save the embedding cache: ", conditionMessage(e))
  )
  
  list(result = result, key = key, from_cache = FALSE)
}

# ---- 4. UMAP + first BERTopic fit (cached by the server) ------------------------

fit_umap_stage <- function(data, embeddings, cfg, sw, log = function(...) NULL) {
  log(sprintf(
    "Reducing dimensions with UMAP (n_neighbors = %d) ...",
    as.integer(cfg$umap_n_neighbors)
  ))
  
  bertopicr::train_bertopic_model(
    data$texts,
    embeddings = embeddings,
    embedding_model = cfg$model_id,
    
    top_n_words = as.integer(cfg$top_n_words),
    ngram_range = as.integer(cfg$ngram_range),
    min_df = as.integer(cfg$min_df),
    stop_words = if (length(sw) > 0L) sw else NULL,
    
    hdbscan_min_cluster_size = as.integer(cfg$hdbscan_min_cluster_size),
    umap_n_neighbors = as.integer(cfg$umap_n_neighbors),
    umap_random_state = as.integer(cfg$seed),
    seed = as.integer(cfg$seed)
  )
}

# ---- Topic labels: leave chosen words out ---------------------------------------

# A term is dropped when it contains any of the words/phrases to exclude. Matching
# is on whole words, ignoring case; a plural ("worker" -> "workers") also matches.
term_contains_phrase <- function(term, phrase) {
  term_words <- strsplit(tolower(term), "[^[:alnum:]]+")[[1L]]
  phrase_words <- strsplit(tolower(phrase), "[^[:alnum:]]+")[[1L]]
  term_words <- term_words[nzchar(term_words)]
  phrase_words <- phrase_words[nzchar(phrase_words)]
  
  n <- length(phrase_words)
  m <- length(term_words)
  
  if (n == 0L || m < n) {
    return(FALSE)
  }
  
  for (s in seq_len(m - n + 1L)) {
    window <- term_words[s:(s + n - 1L)]
    
    if (all(window == phrase_words |
            window == paste0(phrase_words, "s") |
            window == paste0(phrase_words, "es"))) {
      return(TRUE)
    }
  }
  
  FALSE
}

# Individual words (with simple plurals) that appear in the excluded phrases.
exclusion_words <- function(exclude) {
  exclude <- trimws(as.character(exclude))
  exclude <- exclude[nzchar(exclude)]
  
  w <- unlist(strsplit(tolower(exclude), "[^[:alnum:]]+"), use.names = FALSE)
  w <- unique(w[nzchar(w)])
  
  unique(c(w, paste0(w, "s"), paste0(w, "es")))
}

# True when every word of the term is one of the excluded words, in any order
# ("health workers community" when "community health worker" is excluded).
term_only_excluded_words <- function(term, words) {
  term_words <- strsplit(tolower(term), "[^[:alnum:]]+")[[1L]]
  term_words <- term_words[nzchar(term_words)]
  
  length(term_words) > 0L && all(term_words %in% words)
}

filter_label_terms <- function(terms, exclude, loose = TRUE) {
  exclude <- trimws(as.character(exclude))
  exclude <- exclude[nzchar(exclude)]
  
  if (length(exclude) == 0L || length(terms) == 0L) {
    return(terms)
  }
  
  words <- exclusion_words(exclude)
  
  drop <- vapply(
    terms,
    function(term) {
      any(vapply(exclude, function(e) term_contains_phrase(term, e), logical(1))) ||
        (isTRUE(loose) && term_only_excluded_words(term, words))
    },
    logical(1)
  )
  
  kept <- terms[!drop]
  
  # Never leave a topic without a label: fall back to the original terms.
  if (length(kept) == 0L) terms else kept
}

build_auto_labels <- function(topic_terms_df, generic_terms = character(),
                              max_terms = 3L, exclude_terms = character(),
                              exclude_loose = TRUE) {
  topic_terms_df %>%
    group_by(topic_id) %>%
    arrange(rank, .by_group = TRUE) %>%
    summarise(
      topic_label_auto = make_topic_label(
        terms = filter_label_terms(term, exclude_terms, exclude_loose),
        generic_terms = generic_terms,
        max_terms = max_terms
      ),
      .groups = "drop"
    )
}

# Rebuild labels from the stored topic words (no model re-run needed).
relabel_results <- function(r, cfg) {
  lab <- build_auto_labels(
    r$topic_terms_df, cfg$generic_terms, cfg$label_max_terms, cfg$label_exclude_terms,
    cfg$label_exclude_loose %||% TRUE
  )
  lookup <- stats::setNames(lab$topic_label_auto, as.character(lab$topic_id))
  
  v <- r$viz_df
  has <- v$topic_id != -1L & as.character(v$topic_id) %in% names(lookup)
  v$topic_label_full[has] <- unname(lookup[as.character(v$topic_id[has])])
  v$topic_label_short <- unname(vapply(
    v$topic_label_full, make_short_topic_label, character(1),
    max_parts = cfg$label_short_terms
  ))
  v$topic_legend <- ifelse(
    v$topic_id == -1L, "Unclustered", paste0(v$topic_key, " \u00b7 ", v$topic_label_full)
  )
  r$viz_df <- v
  
  s <- r$topic_summary
  hit <- as.character(s$topic_id) %in% names(lookup)
  s$topic_label_full[hit] <- unname(lookup[as.character(s$topic_id[hit])])
  s$topic_label_short <- unname(vapply(
    s$topic_label_full, make_short_topic_label, character(1),
    max_parts = cfg$label_short_terms
  ))
  r$topic_summary <- s
  
  r
}

# ---- 5. HDBSCAN + topic descriptions ---------------------------------------------

cluster_and_describe <- function(topic_model, data, embeddings, cfg, sw,
                                 st_model_fn, log = function(...) NULL) {
  texts <- data$texts
  
  sklearn_text <- reticulate::import("sklearn.feature_extraction.text")
  
  # Optionally treat the excluded label words as stopwords when the topic words
  # are chosen, so the top words come from the rest of the vocabulary.
  if (isTRUE(cfg$exclude_from_topic_words) && length(cfg$label_exclude_terms) > 0L) {
    sw <- unique(c(sw, exclusion_words(cfg$label_exclude_terms)))
  }
  
  topic_vectorizer <- sklearn_text$CountVectorizer(
    stop_words = if (length(sw) > 0L) reticulate::r_to_py(as.list(sw)) else NULL,
    ngram_range = reticulate::tuple(
      as.integer(cfg$ngram_range[1L]),
      as.integer(cfg$ngram_range[2L])
    ),
    min_df = as.integer(cfg$min_df)
  )
  
  hdbscan_py <- reticulate::import("hdbscan")
  umap_embedding <- topic_model$model$umap_model$embedding_
  
  log(sprintf(
    "Clustering with HDBSCAN (min_cluster_size = %d, min_samples = %d, method = %s) ...",
    as.integer(cfg$hdbscan_min_cluster_size),
    as.integer(cfg$hdbscan_min_samples),
    cfg$hdbscan_method
  ))
  
  clusterer <- hdbscan_py$HDBSCAN(
    min_cluster_size = as.integer(cfg$hdbscan_min_cluster_size),
    min_samples = as.integer(cfg$hdbscan_min_samples),
    metric = "euclidean",
    cluster_selection_method = cfg$hdbscan_method,
    prediction_data = TRUE
  )
  
  hdbscan_topics <- as.integer(
    reticulate::py_to_r(clusterer$fit_predict(umap_embedding))
  )
  
  if (length(hdbscan_topics) != data$n) {
    stop(
      "Clustering returned ", length(hdbscan_topics),
      " labels for ", data$n, " papers."
    )
  }
  
  n_topics <- length(setdiff(unique(hdbscan_topics), -1L))
  n_out <- sum(hdbscan_topics == -1L)
  
  log(sprintf(
    "HDBSCAN found %d topics; %d papers (%.1f%%) are Unclustered.",
    n_topics, n_out, 100 * n_out / max(length(hdbscan_topics), 1L)
  ))
  
  if (n_topics == 0L) {
    stop(
      "HDBSCAN found no topics: every paper was left Unclustered. ",
      "Lower 'Minimum topic size' or 'Minimum samples', or try 'leaf'."
    )
  }
  
  topic_model$model$update_topics(
    reticulate::r_to_py(as.list(texts)),
    topics = reticulate::r_to_py(as.list(hdbscan_topics)),
    top_n_words = as.integer(cfg$top_n_words),
    vectorizer_model = topic_vectorizer
  )
  
  if (isTRUE(cfg$use_keybert)) {
    log("Refining topic words with KeyBERT-inspired representation ...")
    
    bertopic_representation <- reticulate::import("bertopic.representation")
    
    keybert_representation <- bertopic_representation$KeyBERTInspired(
      top_n_words = as.integer(cfg$top_n_words),
      nr_repr_docs = as.integer(cfg$keybert_repr_docs),
      nr_samples = as.integer(cfg$keybert_samples),
      nr_candidate_words = as.integer(cfg$keybert_candidate_words),
      random_state = as.integer(cfg$seed)
    )
    
    # Always attach the embedding backend (also for a model reused from the
    # previous run): KeyBERTInspired calls topic_model.embedding_model.embed_documents.
    # select_backend() lives in bertopic.backend._utils in current BERTopic
    # versions; fall back to the sentence-transformers backend class directly.
    st_model <- st_model_fn()
    
    backend <- tryCatch(
      reticulate::import("bertopic.backend._utils")$select_backend(st_model),
      error = function(e) {
        reticulate::import("bertopic.backend")$SentenceTransformerBackend(st_model)
      }
    )
    
    reticulate::py_set_attr(topic_model$model, "embedding_model", backend)
    
    topic_model$model$update_topics(
      reticulate::r_to_py(as.list(texts)),
      top_n_words = as.integer(cfg$top_n_words),
      vectorizer_model = topic_vectorizer,
      representation_model = keybert_representation
    )
  }
  
  topic_info <- reticulate::py_to_r(topic_model$model$get_topic_info())
  
  topic_ids_all <- sort(as.integer(topic_info$Topic[as.integer(topic_info$Topic) != -1L]))
  
  topic_terms_df <- bind_rows(lapply(
    topic_ids_all,
    function(topic_id_value) {
      raw <- reticulate::py_to_r(
        topic_model$model$get_topic(as.integer(topic_id_value))
      )
      
      if (is.null(raw) || length(raw) == 0L) {
        return(tibble(
          topic_id = integer(), rank = integer(),
          term = character(), weight = numeric()
        ))
      }
      
      tibble(
        topic_id = topic_id_value,
        rank = seq_along(raw),
        term = vapply(raw, function(x) as.character(x[[1L]]), character(1)),
        weight = vapply(raw, function(x) as.numeric(x[[2L]]), numeric(1))
      )
    }
  ))
  
  auto_labels <- build_auto_labels(
    topic_terms_df,
    generic_terms = cfg$generic_terms,
    max_terms = cfg$label_max_terms,
    exclude_terms = cfg$label_exclude_terms,
    exclude_loose = cfg$label_exclude_loose %||% TRUE
  )
  
  list(
    hdbscan_topics = hdbscan_topics,
    topic_info = topic_info,
    topic_terms_df = topic_terms_df,
    auto_label_lookup = stats::setNames(
      auto_labels$topic_label_auto,
      as.character(auto_labels$topic_id)
    ),
    label_lookup = stats::setNames(
      as.character(topic_info$Name),
      as.character(as.integer(topic_info$Topic))
    )
  )
}

# ---- 6. Outlier reassignment (embedding centroids, computed in R) ---------------

reassign_outliers_by_embedding <- function(embeddings, topics, threshold) {
  out <- which(topics == -1L)
  topic_ids <- setdiff(unique(topics), -1L)
  
  if (length(out) == 0L || length(topic_ids) == 0L) {
    return(topics)
  }
  
  emb <- as.matrix(embeddings)
  
  centroids <- t(vapply(
    topic_ids,
    function(t) colMeans(emb[topics == t, , drop = FALSE]),
    numeric(ncol(emb))
  ))
  
  centroids <- centroids / sqrt(rowSums(centroids^2))
  emb_norm <- emb / sqrt(rowSums(emb^2))
  
  sim <- emb_norm[out, , drop = FALSE] %*% t(centroids)
  best <- max.col(sim, ties.method = "first")
  best_sim <- sim[cbind(seq_along(out), best)]
  
  # A threshold of 0 (or less) reassigns every outlier, even if its best
  # similarity is slightly negative.
  ok <- if (threshold <= 0) rep(TRUE, length(best)) else best_sim >= threshold
  topics[out[ok]] <- topic_ids[best[ok]]
  topics
}

# ---- 7. Final tables -----------------------------------------------------------------

assemble_results <- function(topic_model, desc, data, emb_result, cfg,
                             log = function(...) NULL) {
  texts <- data$texts
  topic_ids_hdbscan <- desc$hdbscan_topics
  n_out0 <- sum(topic_ids_hdbscan == -1L)
  
  strategy <- cfg$outlier_strategy
  
  topic_ids <- if (strategy == "threshold") {
    log("Reassigning outliers by c-TF-IDF similarity ...")
    as.integer(reticulate::py_to_r(
      topic_model$model$reduce_outliers(
        reticulate::r_to_py(as.list(texts)),
        reticulate::r_to_py(as.integer(topic_ids_hdbscan)),
        strategy = "c-tf-idf",
        threshold = cfg$outlier_threshold
      )
    ))
  } else if (strategy == "embeddings") {
    log("Reassigning outliers by embedding similarity ...")
    reassign_outliers_by_embedding(
      emb_result$embeddings,
      topic_ids_hdbscan,
      cfg$outlier_embedding_threshold
    )
  } else {
    topic_ids_hdbscan
  }
  
  n_out1 <- sum(topic_ids == -1L)
  
  if (strategy != "keep") {
    log(sprintf(
      "%d outliers reassigned; %d remain Unclustered.",
      n_out0 - n_out1, n_out1
    ))
  }
  
  doc_labels <- desc$label_lookup[as.character(topic_ids)]
  doc_labels[is.na(doc_labels)] <- "Unclustered"
  doc_labels_clean <- gsub("_", " ", gsub("^-?\\d+_", "", doc_labels))
  doc_labels_clean[topic_ids == -1L] <- "Unclustered"
  
  doc_labels_auto <- desc$auto_label_lookup[as.character(topic_ids)]
  
  missing_auto <- (is.na(doc_labels_auto) | !nzchar(doc_labels_auto)) & topic_ids != -1L
  doc_labels_auto[missing_auto] <- doc_labels_clean[missing_auto]
  doc_labels_auto[topic_ids == -1L] <- "Unclustered"
  
  doc_labels_full <- unname(doc_labels_auto)
  doc_labels_short <- unname(vapply(
    doc_labels_full,
    make_short_topic_label,
    character(1),
    max_parts = cfg$label_short_terms
  ))
  
  coords <- as.data.frame(topic_model$reduced_embeddings_2d)
  
  if (ncol(coords) != 2L || nrow(coords) != data$n) {
    stop("The 2-D map coordinates do not match the papers.")
  }
  
  names(coords) <- c("x_raw", "y_raw")
  
  mode_tag <- if (isTRUE(cfg$chunk)) "chunked" else "standard"
  
  viz_df <- tibble(
    document_row = seq_len(data$n),
    doc_id = data$ids,
    openalex_url = data$openalex_urls,
    doc_title = data$titles,
    doc_abstract = data$abstracts,
    doc_keywords = data$keywords,
    doc_language = data$languages %||% rep("", data$n),
    doc_year = data$years,
    doc_country = data$countries,
    doc_author = data$authors,
    cited_by = data$cited_by,
    embedding_mode = mode_tag,
    n_chunks = emb_result$chunks_per_document,
    topic_id_hdbscan = topic_ids_hdbscan,
    topic_id = topic_ids,
    topic_key = ifelse(topic_ids == -1L, "Unclustered", sprintf("T%02d", topic_ids)),
    topic_label_full = doc_labels_full,
    topic_label_short = doc_labels_short,
    x_raw = coords$x_raw,
    y_raw = coords$y_raw,
    x = coords$x_raw,
    y = coords$y_raw
  )
  
  topic_sizes <- viz_df %>% count(topic_id, name = "topic_n")
  
  viz_df <- viz_df %>%
    left_join(topic_sizes, by = "topic_id") %>%
    mutate(
      topic_legend = ifelse(
        topic_id == -1L,
        "Unclustered",
        paste0(topic_key, " · ", topic_label_full)
      )
    )
  
  # Topic summary with representative papers
  unique_topic_ids <- setdiff(sort(unique(topic_ids)), -1L)
  
  topic_summary <- bind_rows(lapply(
    unique_topic_ids,
    function(topic_id_value) {
      indices <- which(topic_ids == topic_id_value)
      
      terms_this <- desc$topic_terms_df %>%
        filter(topic_id == topic_id_value) %>%
        arrange(rank)
      
      reps <- tryCatch(
        as.character(reticulate::py_to_r(
          topic_model$model$get_representative_docs(as.integer(topic_id_value))
        )),
        error = function(e) character()
      )
      reps <- reps[!is.na(reps) & nzchar(reps)]
      
      rep_idx <- match(reps, texts)
      rep_titles <- data$titles[rep_idx]
      unmatched <- is.na(rep_idx)
      
      if (any(unmatched)) {
        rep_titles[unmatched] <- stringr::str_trunc(reps[unmatched], width = 180)
      }
      
      rep_titles <- head(rep_titles, 3L)
      rep_titles <- c(rep_titles, rep("", max(0L, 3L - length(rep_titles))))
      
      tibble(
        topic_id = topic_id_value,
        topic_key = sprintf("T%02d", topic_id_value),
        n_documents = length(indices),
        topic_label_short = doc_labels_short[indices[1L]],
        topic_label_full = doc_labels_full[indices[1L]],
        top_terms = paste(terms_this$term, collapse = " | "),
        representative_title_1 = rep_titles[1L],
        representative_title_2 = rep_titles[2L],
        representative_title_3 = rep_titles[3L]
      )
    }
  )) %>%
    arrange(desc(n_documents))
  
  list(
    viz_df = viz_df,
    topic_summary = topic_summary,
    topic_terms_df = desc$topic_terms_df,
    n_topics = length(unique_topic_ids),
    n_unclustered = n_out1,
    n_unclustered_hdbscan = n_out0
  )
}

# ==============================================================================
# MAP BUILDER  (the interactive map code from the original script, wrapped)
# ==============================================================================



build_map <- function(viz_df, records_raw, cfg) {
  REMOVE_OUTLIERS_FROM_MAP <- isTRUE(cfg$remove_outliers_from_map)
  SHOW_SMALL_LABELS_BY_DEFAULT <- isTRUE(cfg$show_small_labels)
  MAP_TITLE <- cfg$map_title
  LABEL_MIN_DISTANCE <- cfg$label_min_distance
  LABEL_NUDGE_ITERATIONS <- 200L
  LABEL_MAX_MOVE <- 0.5
  FIX_MAP_RANGE <- isTRUE(cfg$fix_map_range)
  
  # Display jitter (x_raw / y_raw are kept untouched)
  set.seed(cfg$seed)
  jitter_x <- cfg$jitter_frac * stats::sd(viz_df$x_raw)
  jitter_y <- cfg$jitter_frac * stats::sd(viz_df$y_raw)
  viz_df$x <- viz_df$x_raw
  viz_df$y <- viz_df$y_raw
  if (is.finite(jitter_x) && jitter_x > 0) {
    viz_df$x <- viz_df$x + stats::rnorm(nrow(viz_df), sd = jitter_x)
  }
  if (is.finite(jitter_y) && jitter_y > 0) {
    viz_df$y <- viz_df$y + stats::rnorm(nrow(viz_df), sd = jitter_y)
  }
  
  map_df <- viz_df
  
  if (REMOVE_OUTLIERS_FROM_MAP) {
    map_df <- map_df %>%
      filter(
        topic_id != -1L
      )
    
    cat(
      "Removed Unclustered points from the map. Remaining documents: ",
      nrow(map_df),
      "\n",
      sep = ""
    )
  }
  
  if (nrow(map_df) == 0L) {
    stop(
      "No documents remain for mapping."
    )
  }
  
  # Citation-based point sizes
  map_df$size_var <- case_when(
    is.na(map_df$cited_by) ~ 4.0,
    map_df$cited_by == 0  ~ 2.5,
    map_df$cited_by == 1  ~ 3.2,
    map_df$cited_by == 2  ~ 4.0,
    map_df$cited_by <= 4  ~ 4.8,
    map_df$cited_by <= 8  ~ 5.8,
    map_df$cited_by <= 15 ~ 6.8,
    map_df$cited_by <= 30 ~ 7.8,
    TRUE                  ~ 9.0
  )
  
  # Use the stable topic key (T00, T01, ...) as Plotly's internal cluster
  # identifier. Display labels remain presentation metadata only. This prevents
  # missing, duplicated, or regenerated labels from collapsing the map traces.
  cluster_levels <- map_df %>%
    filter(topic_id != -1L) %>%
    distinct(topic_id, topic_key) %>%
    arrange(topic_id) %>%
    pull(topic_key)
  
  map_df <- map_df %>%
    mutate(
      cluster = factor(
        topic_key,
        levels = c(cluster_levels, "Unclustered")
      ),
      title_wrap = wrap_hover_text(
        escape_html(doc_title),
        80L
      ),
      abstract_wrap = wrap_hover_text(
        escape_html(doc_abstract),
        90L
      ),
      keywords_wrap = wrap_hover_text(
        escape_html(doc_keywords),
        90L
      ),
      year_line = ifelse(
        is.na(doc_year),
        "",
        paste0(
          "<br><b>Year:</b> ",
          doc_year
        )
      ),
      keywords_line = ifelse(
        keywords_wrap == "",
        "",
        paste0(
          "<br><br><b>Keywords:</b> ",
          keywords_wrap
        )
      ),
      hover_txt = paste0(
        "<b>",
        topic_key,
        " · ",
        topic_label_full,
        "</b>",
        "<br><b>Topic documents:</b> ",
        topic_n,
        year_line,
        ifelse(
          is.na(cited_by),
          "",
          paste0("<br><b>Citations:</b> ", cited_by)
        ),
        "<br><br><b>",
        title_wrap,
        "</b>",
        keywords_line,
        ifelse(
          abstract_wrap == "",
          "",
          paste0(
            "<br><br>",
            abstract_wrap
          )
        )
      )
    )
  
  clusters <- setdiff(
    levels(map_df$cluster),
    "Unclustered"
  )
  
  if (length(clusters) == 0L) {
    stop(
      "No clustered topics were found for the map."
    )
  }
  
  centroids_raw <- map_df %>%
    filter(
      topic_id != -1L
    ) %>%
    group_by(
      cluster
    ) %>%
    group_modify(
      ~ {
        mean_x <- mean(
          .x$x,
          na.rm = TRUE
        )
        
        mean_y <- mean(
          .x$y,
          na.rm = TRUE
        )
        
        closest_index <- which.min(
          (.x$x - mean_x)^2 +
            (.x$y - mean_y)^2
        )
        
        tibble(
          cx = .x$x[closest_index],
          cy = .x$y[closest_index],
          n = nrow(.x),
          topic_key = .x$topic_key[1L],
          topic_label_short = .x$topic_label_short[1L],
          topic_label_full = .x$topic_label_full[1L],
          topic_legend = .x$topic_legend[1L]
        )
      }
    ) %>%
    ungroup() %>%
    arrange(
      desc(n)
    )
  
  # Spatially informed colour palette
  if (nrow(centroids_raw) == 1L) {
    hues <- 210
    saturations <- 70
  } else {
    cx_norm <- scales::rescale(
      centroids_raw$cx
    )
    
    cy_norm <- scales::rescale(
      centroids_raw$cy
    )
    
    map_cx <- mean(cx_norm)
    map_cy <- mean(cy_norm)
    
    angles <- atan2(
      cy_norm - map_cy,
      cx_norm - map_cx
    )
    
    hues <- scales::rescale(
      angles,
      to = c(0, 360)
    )
    
    distance_from_center <- sqrt(
      (cx_norm - map_cx)^2 +
        (cy_norm - map_cy)^2
    )
    
    saturations <- if (
      length(unique(distance_from_center)) == 1L
    ) {
      rep(
        70,
        length(distance_from_center)
      )
    } else {
      scales::rescale(
        distance_from_center,
        to = c(55, 90)
      )
    }
  }
  
  # Topics whose centroids lie in the same direction get nearly the same hue.
  # To tell them apart, lightness steps through three levels along the hue
  # order, so neighbouring hues differ in lightness as well.
  lightness <- rep(62, length(hues))
  lightness[order(hues)] <- rep(c(62, 46, 76), length.out = length(hues))
  
  cluster_colors <- mapply(
    hsl_to_hex,
    hues,
    saturations,
    lightness
  )
  
  palette <- setNames(
    cluster_colors,
    as.character(centroids_raw$cluster)
  )
  
  # Topic-label sizing and nudging
  centroids <- centroids_raw
  
  centroids$font_size <- if (
    length(unique(centroids$n)) == 1L
  ) {
    rep(12, nrow(centroids))
  } else {
    scales::rescale(
      sqrt(centroids$n),
      to = c(9, 15)
    )
  }
  
  large_threshold <- as.numeric(
    stats::quantile(
      centroids$n,
      0.75,
      names = FALSE
    )
  )
  
  centroids$label_group <- ifelse(
    centroids$n >= large_threshold,
    "large",
    "small"
  )
  
  centroids <- nudge_labels(
    centroids,
    min_dist = LABEL_MIN_DISTANCE,
    iterations = LABEL_NUDGE_ITERATIONS,
    max_move = LABEL_MAX_MOVE
  )
  
  make_annotations <- function(data) {
    lapply(
      seq_len(nrow(data)),
      function(i) {
        row <- data[i, ]
        is_large <- row$label_group == "large"
        
        list(
          x = row$cx,
          y = row$cy,
          text = as.character(
            row$topic_label_short
          ),
          showarrow = FALSE,
          captureevents = TRUE,
          name = as.character(row$topic_key),
          xanchor = "center",
          yanchor = "middle",
          font = list(
            size = row$font_size,
            color = ifelse(
              is_large,
              "#111111",
              "#444444"
            ),
            family = "Arial, sans-serif"
          ),
          bgcolor = "rgba(255,255,255,0.82)",
          bordercolor = "rgba(0,0,0,0)",
          borderpad = 3
        )
      }
    )
  }
  
  large_annotations <- make_annotations(
    centroids %>%
      filter(
        label_group == "large"
      )
  )
  
  small_annotations <- make_annotations(
    centroids %>%
      filter(
        label_group == "small"
      )
  )
  
  initial_annotations <- if (SHOW_SMALL_LABELS_BY_DEFAULT) {
    c(
      large_annotations,
      small_annotations
    )
  } else {
    large_annotations
  }
  
  # Build traces
  plot_object <- plot_ly(
    source = "topicmap"
  )
  
  outlier_df <- map_df %>%
    filter(
      topic_id == -1L
    )
  
  # Plotly trace indexes are zero-based. The outlier trace is added first.
  outlier_trace_index <- 0L
  
  if (
    nrow(outlier_df) > 0L &&
    !REMOVE_OUTLIERS_FROM_MAP
  ) {
    plot_object <- plot_object %>%
      add_trace(
        data = outlier_df,
        x = ~x,
        y = ~y,
        type = "scattergl",
        mode = "markers",
        name = outlier_df$topic_legend[1L],
        legendgroup = "Unclustered",
        showlegend = TRUE,
        visible = "legendonly",
        legendrank = 1000,
        marker = list(
          size = 4,
          color = "#999999",
          opacity = 0.55,
          symbol = "circle-open",
          line = list(
            width = 1.2,
            color = "#999999"
          )
        ),
        hovertemplate = "%{text}<extra></extra>",
        text = ~hover_txt,
        customdata = ~openalex_url
      )
  }
  
  for (cluster_name in clusters) {
    cluster_data <- map_df %>%
      filter(
        as.character(cluster) == cluster_name
      )
    
    if (nrow(cluster_data) == 0L) {
      next
    }
    
    legend_name <- cluster_data$topic_legend[1L]
    
    plot_object <- plot_object %>%
      add_trace(
        data = cluster_data,
        x = ~x,
        y = ~y,
        type = "scattergl",
        mode = "markers",
        name = legend_name,
        legendgroup = cluster_name,
        showlegend = TRUE,
        marker = list(
          size = cluster_data$size_var,
          color = unname(
            palette[cluster_name]
          ),
          opacity = 0.85,
          line = list(
            width = 0.4,
            color = "rgba(255,255,255,0.6)"
          )
        ),
        hovertemplate = "%{text}<extra></extra>",
        text = ~hover_txt,
        customdata = ~openalex_url
      )
  }
  
  # Controls (label controls and the topic list button live in the bar below the map)
  menus <- list()
  
  if (
    nrow(outlier_df) > 0L &&
    !REMOVE_OUTLIERS_FROM_MAP
  ) {
    menus <- c(
      menus,
      list(
        list(
          type = "buttons",
          direction = "left",
          x = 0.01,
          y = 1.07,
          bgcolor = "white",
          bordercolor = "#cccccc",
          font = list(size = 11),
          buttons = list(
            list(
              label = "Show outliers",
              method = "restyle",
              args = list(
                list(visible = TRUE),
                list(outlier_trace_index)
              )
            ),
            list(
              label = "Hide outliers",
              method = "restyle",
              args = list(
                list(visible = FALSE),
                list(outlier_trace_index)
              )
            )
          )
        )
      )
    )
  }
  
  # Axis ranges. With FIX_MAP_RANGE = FALSE (default) Plotly autoscales to the
  # visible points, so the map moves when Unclustered points are shown/hidden
  # and can rescale as the year filter changes. With TRUE the ranges are fixed to
  # cover ALL points (including Unclustered), so the map never moves.
  axis_range <- function(values, pad = 0.03) {
    value_range <- range(values, na.rm = TRUE)
    span <- diff(value_range)
    
    if (!is.finite(span) || span == 0) {
      span <- 1
    }
    
    value_range + c(-1, 1) * pad * span
  }
  
  x_axis <- list(
    title = "",
    zeroline = FALSE,
    showgrid = FALSE
  )
  
  y_axis <- list(
    title = "",
    zeroline = FALSE,
    showgrid = FALSE
  )
  
  if (FIX_MAP_RANGE) {
    x_axis$range <- unname(axis_range(map_df$x))
    y_axis$range <- unname(axis_range(map_df$y))
  }
  
  plot_object <- plot_object %>%
    layout(
      title = list(
        text = MAP_TITLE,
        font = list(
          size = 16,
          family = "Arial, sans-serif",
          color = "#222222"
        ),
        x = 0.5
      ),
      annotations = initial_annotations,
      showlegend = FALSE,
      legend = list(
        x = 0.995,
        xanchor = "right",
        y = 0.98,
        yanchor = "top",
        title = list(
          text = "<b>Topics</b>"
        ),
        itemclick = "toggle",
        itemdoubleclick = "toggleothers",
        font = list(
          size = 10,
          family = "Arial, sans-serif"
        ),
        bgcolor = "rgba(255,255,255,0.9)",
        bordercolor = "#dddddd",
        borderwidth = 1
      ),
      updatemenus = menus,
      paper_bgcolor = "white",
      plot_bgcolor = "white",
      xaxis = x_axis,
      yaxis = y_axis,
      margin = list(
        l = 10,
        r = 10,
        t = 60,
        b = 100
      )
    )
  
  # ── Interactive controls: colour-by, year slider / play, topic highlight ──────
  # Everything below only changes how the existing points are displayed in the
  # browser. Topic assignments and point positions are not touched.
  
  # One data frame per Plotly trace, in the same order the traces were added.
  trace_frames <- list()
  
  if (
    nrow(outlier_df) > 0L &&
    !REMOVE_OUTLIERS_FROM_MAP
  ) {
    trace_frames[[length(trace_frames) + 1L]] <- outlier_df
  }
  
  for (cluster_name in clusters) {
    cluster_frame <- map_df %>%
      filter(
        as.character(cluster) == cluster_name
      )
    
    if (nrow(cluster_frame) > 0L) {
      trace_frames[[length(trace_frames) + 1L]] <- cluster_frame
    }
  }
  
  # First value of a multi-valued field (values separated by "|"). OpenAlex
  # exports some fields as URLs (e.g. https://openalex.org/study-designs/
  # randomized-controlled-trial); those are shortened to a readable name
  # ("Randomized controlled trial").
  first_value <- function(x) {
    x <- as.character(x)
    x[is.na(x)] <- ""
    x <- stringr::str_squish(
      stringr::str_split_fixed(x, "\\|", 2L)[, 1L]
    )
    
    is_url <- stringr::str_detect(x, "^https?://")
    
    x[is_url] <- x[is_url] %>%
      stringr::str_remove("/+$") %>%
      stringr::str_extract("[^/]+$") %>%
      stringr::str_replace_all("[-_]+", " ") %>%
      stringr::str_to_sentence()
    
    x[is.na(x) | !nzchar(x)] <- "Unknown"
    x
  }
  
  make_continuous_mode <- function(
    key,
    label,
    values,
    option,
    min_label,
    max_label,
    begin = 0,
    end = 1,
    direction = 1
  ) {
    finite_values <- is.finite(values)
    
    if (!any(finite_values)) {
      return(NULL)
    }
    
    value_range <- range(values[finite_values])
    
    if (value_range[1L] == value_range[2L]) {
      value_range <- value_range + c(-0.5, 0.5)
    }
    
    stops <- scales::viridis_pal(
      option = option,
      begin = begin,
      end = end,
      direction = direction
    )(9L)
    
    color_fun <- scales::col_numeric(
      palette = stops,
      domain = value_range,
      na.color = "#BBBBBB"
    )
    
    list(
      def = list(
        key = key,
        label = label,
        type = "continuous",
        min_label = as.character(min_label),
        max_label = as.character(max_label),
        stops = as.list(stops)
      ),
      colors = color_fun(values)
    )
  }
  
  make_categorical_mode <- function(key, label, values, max_levels = 12L) {
    counts <- sort(table(values), decreasing = TRUE)
    keep <- names(counts)[seq_len(min(max_levels, length(counts)))]
    grouped <- ifelse(values %in% keep, values, "Other")
    
    pal <- scales::hue_pal()(length(keep))
    names(pal) <- keep
    
    if ("Unknown" %in% keep) {
      pal[["Unknown"]] <- "#BBBBBB"
    }
    
    if (any(grouped == "Other")) {
      pal <- c(pal, Other = "#BBBBBB")
    }
    
    list(
      def = list(
        key = key,
        label = label,
        type = "categorical",
        labels = as.list(names(pal)),
        colors = as.list(unname(pal))
      ),
      colors = unname(pal[grouped])
    )
  }
  
  mode_defs <- list()
  mode_colors <- list()
  
  register_mode <- function(mode) {
    if (is.null(mode)) {
      return(invisible(NULL))
    }
    
    colors <- mode$colors
    colors[is.na(colors)] <- "#BBBBBB"
    
    mode_defs[[length(mode_defs) + 1L]] <<- mode$def
    mode_colors[[mode$def$key]] <<- colors
    
    invisible(NULL)
  }
  
  topic_point_colors <- unname(
    palette[as.character(map_df$cluster)]
  )
  
  register_mode(
    list(
      def = list(
        key = "topic",
        label = "Topic",
        type = "topic"
      ),
      colors = topic_point_colors
    )
  )
  
  if (any(!is.na(map_df$doc_year))) {
    register_mode(
      make_continuous_mode(
        key = "year",
        label = "Year",
        values = as.numeric(map_df$doc_year),
        option = "D",
        # Light = oldest papers, darkest = most recent. The palette is trimmed at
        # the pale end so the oldest papers stay visible on a white background.
        begin = 0,
        end = 0.9,
        direction = -1,
        min_label = min(map_df$doc_year, na.rm = TRUE),
        max_label = max(map_df$doc_year, na.rm = TRUE)
      )
    )
  }
  
  if (any(!is.na(map_df$cited_by))) register_mode(
    make_continuous_mode(
      key = "citations",
      label = "Citations",
      values = log10(1 + map_df$cited_by),
      option = "A",
      # Light = few citations, darkest = most citations. The palette is trimmed
      # at the pale end so uncited papers stay visible on a white background.
      begin = 0,
      end = 0.85,
      direction = -1,
      min_label = 0,
      max_label = suppressWarnings(max(map_df$cited_by, na.rm = TRUE))
    )
  )
  
  categorical_sources <- as.character(cfg$color_columns)
  
  for (source_col in categorical_sources) {
    if (!(source_col %in% names(records_raw))) {
      next
    }
    
    source_values <- first_value(
      records_raw[[source_col]][map_df$document_row]
    )
    
    if (length(unique(source_values)) < 2L) {
      next
    }
    
    register_mode(
      make_categorical_mode(
        key = paste0(
          "cat_",
          gsub("[^a-z0-9]+", "_", tolower(source_col))
        ),
        label = source_col,
        values = source_values
      )
    )
  }
  
  year_values <- map_df$doc_year[!is.na(map_df$doc_year)]
  
  interactive_payload <- list(
    modes = unname(mode_defs),
    traces = lapply(
      trace_frames,
      function(frame) {
        row_index <- match(
          frame$document_row,
          map_df$document_row
        )
        
        list(
          group = if (frame$topic_id[1L] == -1L) {
            "Unclustered"
          } else {
            frame$topic_key[1L]
          },
          year = as.list(
            ifelse(
              is.na(frame$doc_year),
              0L,
              as.integer(frame$doc_year)
            )
          ),
          colors = lapply(
            mode_colors,
            function(v) as.list(v[row_index])
          )
        )
      }
    ),
    year_min = if (length(year_values) > 0L) min(year_values) else 0L,
    year_max = if (length(year_values) > 0L) max(year_values) else 0L,
    
    # Label controls on the map page
    labels = lapply(
      seq_len(nrow(centroids)),
      function(i) {
        list(
          key = as.character(centroids$topic_key[i]),
          group = as.character(centroids$label_group[i]),
          size = as.numeric(centroids$font_size[i]),
          x = as.numeric(centroids$cx[i]),
          y = as.numeric(centroids$cy[i])
        )
      }
    ),
    topic_terms = {
      term_tbl <- map_df %>%
        filter(topic_id != -1L) %>%
        distinct(topic_key, topic_label_full)
      
      stats::setNames(
        lapply(
          term_tbl$topic_label_full,
          function(x) as.list(stringr::str_split(x, "\\s*\u00b7\\s*")[[1L]])
        ),
        term_tbl$topic_key
      )
    },
    label_mode = if (SHOW_SMALL_LABELS_BY_DEFAULT) "all" else "large",
    label_terms = as.integer(cfg$label_short_terms %||% 2L)
  )
  
  interactive_js <- r"---(
function(el, x, payload) {

  // Open the OpenAlex page of a paper when its dot is clicked on the map.
  // customdata holds the OpenAlex work URL (https://openalex.org/W...), falling
  // back to the DOI URL for papers without an OpenAlex ID.
  el.on('plotly_click', function(d) {
    if (!d || !d.points || d.points.length === 0) { return; }

    var url = d.points[0].customdata;

    if (url && String(url).indexOf('http') === 0) {
      window.open(url, '_blank');
    }
  });

  var tries = 0;

  function init() {
    if (!el.data || !el._fullData) {
      tries += 1;
      if (tries < 50) { setTimeout(init, 200); }
      return;
    }
    setup();
  }

  init();

  function setup() {
    var traces = payload.traces || [];

    if (traces.length !== el.data.length) {
      console.warn('Interactive controls disabled: trace count mismatch.');
      return;
    }

    var modes = [].concat(payload.modes || []);
    var yearMin = payload.year_min;
    var yearMax = payload.year_max;
    var hasYears = yearMin > 0 && yearMax > yearMin;

    traces.forEach(function(t) {
      t.year = [].concat(t.year);
      Object.keys(t.colors).forEach(function(k) {
        t.colors[k] = [].concat(t.colors[k]);
      });
    });

    var orig = el.data.map(function(t) {
      return { x: Array.from(t.x), y: Array.from(t.y) };
    });

    var groupNames = {};
    el.data.forEach(function(t, i) {
      groupNames[traces[i].group] = t.name;
    });

    var state = {
      mode: 'topic',
      year: yearMax,
      cumulative: true,
      highlight: null,
      timer: null
    };

    var rgbCache = {};

    function rgba(hex, alpha) {
      var c = rgbCache[hex];
      if (!c) {
        var h = String(hex).replace('#', '');
        c = [
          parseInt(h.substr(0, 2), 16),
          parseInt(h.substr(2, 2), 16),
          parseInt(h.substr(4, 2), 16)
        ];
        rgbCache[hex] = c;
      }
      return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + alpha + ')';
    }

    function passesYear(yr) {
      if (!hasYears) { return true; }
      if (yr === 0) { return state.cumulative; }
      return state.cumulative ? (yr <= state.year) : (yr === state.year);
    }

    var statusEl;

    function render() {
      var xs = [], ys = [], xyIdx = [];
      var cols = [], colIdx = [];
      var shown = 0, total = 0;

      for (var i = 0; i < traces.length; i++) {
        var tr = traces[i];
        var isOutlier = tr.group === 'Unclustered';
        var n = orig[i].x.length;
        var px = new Array(n), py = new Array(n);
        var pc = isOutlier ? null : new Array(n);
        var dim = state.highlight && tr.group !== state.highlight;
        var modeColors = tr.colors[state.mode];

        for (var j = 0; j < n; j++) {
          var visible = passesYear(tr.year[j]);

          if (visible) {
            px[j] = orig[i].x[j];
            py[j] = orig[i].y[j];
          } else {
            px[j] = null;
            py[j] = null;
          }

          if (!isOutlier) {
            total += 1;
            if (visible) { shown += 1; }
            pc[j] = rgba(modeColors[j], dim ? 0.08 : 1);
          }
        }

        xs.push(px);
        ys.push(py);
        xyIdx.push(i);

        if (!isOutlier) {
          cols.push(pc);
          colIdx.push(i);
        }
      }

      Plotly.restyle(el, { x: xs, y: ys }, xyIdx);
      Plotly.restyle(el, { 'marker.color': cols }, colIdx);

      var text = shown + ' of ' + total + ' clustered papers shown';
      if (state.highlight) {
        text += ' · highlighting ' + (groupNames[state.highlight] || state.highlight);
      }
      if (statusEl) { statusEl.textContent = text; }
    }

    function setHighlight(group) {
      state.highlight = group;
      render();
    }

    // Legend click / map label click: highlight a topic instead of hiding it.
    el.on('plotly_legendclick', function(ev) {
      var g = el.data[ev.curveNumber].legendgroup;
      if (g === 'Unclustered') { return true; }
      setHighlight(state.highlight === g ? null : g);
      return false;
    });

    el.on('plotly_legenddoubleclick', function(ev) {
      var g = el.data[ev.curveNumber].legendgroup;
      if (g === 'Unclustered') { return true; }
      setHighlight(null);
      return false;
    });

    el.on('plotly_clickannotation', function(ev) {
      var name = ev && ev.annotation && ev.annotation.name;
      if (name && groupNames[name]) {
        setHighlight(state.highlight === name ? null : name);
      }
    });

    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') { setHighlight(null); }
    });

    // ── Control bar ───────────────────────────────────────────────────────────

    function make(tag, css, text) {
      var n = document.createElement(tag);
      if (css) { n.style.cssText = css; }
      if (text) { n.textContent = text; }
      return n;
    }

    var buttonCss = 'border:1px solid #ccc;background:#fff;border-radius:3px;' +
      'padding:2px 8px;cursor:pointer;font:12px Arial,sans-serif;';

    var bar = make(
      'div',
      'position:absolute;left:10px;right:10px;bottom:6px;z-index:20;' +
      'font:12px Arial,sans-serif;color:#333;background:rgba(255,255,255,0.94);' +
      'border:1px solid #ddd;border-radius:4px;padding:6px 10px;' +
      'display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;'
    );

    // Colour-by
    var colorWrap = make('span');
    colorWrap.appendChild(make('span', 'margin-right:6px;', 'Colour by'));

    var select = make('select', 'font:12px Arial,sans-serif;');
    modes.forEach(function(m) {
      var opt = document.createElement('option');
      opt.value = m.key;
      opt.textContent = m.label;
      select.appendChild(opt);
    });
    colorWrap.appendChild(select);
    bar.appendChild(colorWrap);

    // Year slider, play and cumulative toggle
    var slider, yearLabel, playBtn, cumulative;

    if (hasYears) {
      var yearWrap = make('span', 'display:flex;align-items:center;gap:8px;');

      yearWrap.appendChild(make('span', '', 'Year'));

      slider = document.createElement('input');
      slider.type = 'range';
      slider.min = yearMin;
      slider.max = yearMax;
      slider.step = 1;
      slider.value = yearMax;
      slider.style.cssText = 'width:240px;';
      yearWrap.appendChild(slider);

      yearLabel = make('b', 'min-width:34px;', String(yearMax));
      yearWrap.appendChild(yearLabel);

      playBtn = make('button', buttonCss, 'Play');
      yearWrap.appendChild(playBtn);

      var cumLabel = make('label', 'display:flex;align-items:center;gap:4px;');
      cumulative = document.createElement('input');
      cumulative.type = 'checkbox';
      cumulative.checked = true;
      cumLabel.appendChild(cumulative);
      cumLabel.appendChild(make('span', '', 'Cumulative'));
      yearWrap.appendChild(cumLabel);

      bar.appendChild(yearWrap);
    }

    var resetBtn = make('button', buttonCss, 'Clear highlight');
    bar.appendChild(resetBtn);

    statusEl = make('span', 'color:#666;', '');
    bar.appendChild(statusEl);

    var keyEl = make('div', 'flex-basis:100%;display:flex;flex-wrap:wrap;gap:4px 12px;align-items:center;');
    bar.appendChild(keyEl);

    function renderKey() {
      while (keyEl.firstChild) { keyEl.removeChild(keyEl.firstChild); }

      var m = null;
      modes.forEach(function(mm) { if (mm.key === state.mode) { m = mm; } });
      if (!m) { return; }

      if (m.type === 'topic') {
        keyEl.appendChild(make(
          'span', 'color:#666;',
          'Colours show topics. Click a legend entry or a map label to highlight a topic; click again, press Esc, or use Clear highlight to reset.'
        ));
      } else if (m.type === 'continuous') {
        keyEl.appendChild(make('span', '', m.label + ': ' + m.min_label));
        keyEl.appendChild(make(
          'span',
          'display:inline-block;width:160px;height:10px;border-radius:2px;' +
          'background:linear-gradient(to right,' + [].concat(m.stops).join(',') + ');'
        ));
        keyEl.appendChild(make('span', '', String(m.max_label)));
      } else {
        var labels = [].concat(m.labels);
        var colors = [].concat(m.colors);
        labels.forEach(function(lab, k) {
          var chip = make('span', 'display:inline-flex;align-items:center;gap:4px;');
          chip.appendChild(make(
            'span',
            'display:inline-block;width:10px;height:10px;border-radius:50%;background:' + colors[k] + ';'
          ));
          chip.appendChild(make('span', '', lab));
          keyEl.appendChild(chip);
        });
      }
    }

    function stopPlay() {
      if (state.timer) {
        clearInterval(state.timer);
        state.timer = null;
      }
      if (playBtn) { playBtn.textContent = 'Play'; }
    }

    select.addEventListener('change', function() {
      state.mode = select.value;
      renderKey();
      render();
    });

    resetBtn.addEventListener('click', function() { setHighlight(null); });

    if (hasYears) {
      slider.addEventListener('input', function() {
        stopPlay();
        state.year = parseInt(slider.value, 10);
        yearLabel.textContent = String(state.year);
        render();
      });

      cumulative.addEventListener('change', function() {
        state.cumulative = cumulative.checked;
        render();
      });

      playBtn.addEventListener('click', function() {
        if (state.timer) { stopPlay(); return; }

        if (state.year >= yearMax) {
          state.year = yearMin;
          slider.value = yearMin;
          yearLabel.textContent = String(yearMin);
          render();
        }

        playBtn.textContent = 'Pause';

        state.timer = setInterval(function() {
          if (state.year >= yearMax) { stopPlay(); return; }
          state.year += 1;
          slider.value = state.year;
          yearLabel.textContent = String(state.year);
          render();
        }, 700);
      });
    }

    // ── Topic list button and label controls ─────────────────────────────────

    var terms = payload.topic_terms || {};
    var labelInfo = [].concat(payload.labels || []);

    var maxTerms = 1;
    Object.keys(terms).forEach(function(k) {
      terms[k] = [].concat(terms[k]);
      if (terms[k].length > maxTerms) { maxTerms = terms[k].length; }
    });
    maxTerms = Math.min(maxTerms, 6);

    var labelState = {
      mode: String([].concat(payload.label_mode || 'large')[0]),
      terms: Math.max(1, Math.min(maxTerms, Number([].concat(payload.label_terms || 2)[0]))),
      scale: 1
    };

    function termText(key, n) {
      var tt = terms[key];
      if (!tt || tt.length === 0) { return key; }
      return tt.slice(0, n).join(' \u00b7 ');
    }

    function applyLabels() {
      var anns = [];

      if (labelState.mode !== 'none') {
        labelInfo.forEach(function(L) {
          L.group = String(L.group); L.key = String(L.key);
          if (labelState.mode === 'large' && L.group !== 'large') { return; }

          anns.push({
            x: L.x, y: L.y,
            text: termText(L.key, labelState.terms),
            showarrow: false,
            captureevents: true,
            name: L.key,
            xanchor: 'center', yanchor: 'middle',
            font: {
              size: Math.max(6, Math.round(L.size * labelState.scale)),
              color: L.group === 'large' ? '#111111' : '#444444',
              family: 'Arial, sans-serif'
            },
            bgcolor: 'rgba(255,255,255,0.82)',
            bordercolor: 'rgba(0,0,0,0)',
            borderpad: 3
          });
        });
      }

      Plotly.relayout(el, { annotations: anns });
    }

    function applyLegendNames() {
      var names = [], idx = [];

      traces.forEach(function(tr, i) {
        if (tr.group === 'Unclustered') { return; }
        var nm = tr.group + ' \u00b7 ' + termText(tr.group, labelState.terms);
        names.push(nm);
        idx.push(i);
        groupNames[tr.group] = nm;
      });

      if (idx.length > 0) { Plotly.restyle(el, { name: names }, idx); }
    }

    // Topic list (Plotly legend): hidden until the button is clicked.
    var legendOn = false;
    var legendBtn = make('button', buttonCss, 'Show topic list');
    legendBtn.addEventListener('click', function() {
      legendOn = !legendOn;
      Plotly.relayout(el, { showlegend: legendOn });
      legendBtn.textContent = legendOn ? 'Hide topic list' : 'Show topic list';
    });
    bar.insertBefore(legendBtn, bar.firstChild);

    // Labels: which topics, how many terms, text size.
    var labelWrap = make('span', 'display:flex;align-items:center;gap:8px;');
    labelWrap.appendChild(make('span', '', 'Labels'));

    var modeSel = make('select', 'font:12px Arial,sans-serif;');
    [['large', 'Larger topics'], ['all', 'All topics'], ['none', 'None']].forEach(function(o) {
      var opt = document.createElement('option');
      opt.value = o[0];
      opt.textContent = o[1];
      modeSel.appendChild(opt);
    });
    modeSel.value = labelState.mode;
    labelWrap.appendChild(modeSel);

    labelWrap.appendChild(make('span', '', 'Terms'));
    var termsSel = make('select', 'font:12px Arial,sans-serif;');
    for (var tn = 1; tn <= maxTerms; tn++) {
      var topt = document.createElement('option');
      topt.value = String(tn);
      topt.textContent = String(tn);
      termsSel.appendChild(topt);
    }
    termsSel.value = String(labelState.terms);
    labelWrap.appendChild(termsSel);

    labelWrap.appendChild(make('span', '', 'Size'));
    var sizeRange = document.createElement('input');
    sizeRange.type = 'range';
    sizeRange.min = 50;
    sizeRange.max = 200;
    sizeRange.step = 10;
    sizeRange.value = 100;
    sizeRange.style.cssText = 'width:90px;';
    labelWrap.appendChild(sizeRange);

    bar.insertBefore(labelWrap, colorWrap.nextSibling);

    modeSel.addEventListener('change', function() {
      labelState.mode = modeSel.value;
      applyLabels();
    });

    termsSel.addEventListener('change', function() {
      labelState.terms = parseInt(termsSel.value, 10);
      applyLabels();
      applyLegendNames();
    });

    sizeRange.addEventListener('input', function() {
      labelState.scale = parseInt(sizeRange.value, 10) / 100;
      applyLabels();
    });

    // ── PNG export ───────────────────────────────────────────────────────────
    // The toolbar camera can drop the points of WebGL (scattergl) traces. This
    // export redraws the CURRENT view (year, colours, highlight, labels, zoom)
    // in an off-screen SVG plot and saves that, at a chosen resolution.
    var exportWrap = make('span', 'display:flex;align-items:center;gap:8px;');
    exportWrap.appendChild(make('span', '', 'Export PNG'));

    var resSel = make('select', 'font:12px Arial,sans-serif;');
    [['2', 'Standard (x2)'], ['4', 'High (x4)'], ['6', 'Poster (x6)']].forEach(function(o) {
      var opt = document.createElement('option');
      opt.value = o[0];
      opt.textContent = o[1];
      resSel.appendChild(opt);
    });
    resSel.value = '4';
    exportWrap.appendChild(resSel);

    var exportBtn = make('button', buttonCss, 'Download map');
    exportWrap.appendChild(exportBtn);
    bar.insertBefore(exportWrap, labelWrap.nextSibling);

    exportBtn.addEventListener('click', function() {
      var w = Math.max(600, el.clientWidth);
      var h = Math.max(400, el.clientHeight);
      var factor = parseInt(resSel.value, 10);

      var data = el.data.map(function(tr) {
        var out = {
          type: 'scatter',
          mode: 'markers',
          x: tr.x, y: tr.y,
          name: tr.name,
          legendgroup: tr.legendgroup,
          showlegend: tr.showlegend !== false,
          visible: tr.visible,
          marker: tr.marker
        };
        return JSON.parse(JSON.stringify(out));
      });

      var full = el._fullLayout;
      var lay = JSON.parse(JSON.stringify({
        title: el.layout.title,
        annotations: el.layout.annotations || [],
        legend: el.layout.legend,
        paper_bgcolor: 'white',
        plot_bgcolor: 'white'
      }));
      lay.showlegend = legendOn;
      lay.width = w;
      lay.height = h;
      lay.autosize = false;
      lay.margin = { l: 10, r: 10, t: 60, b: 20 };
      lay.xaxis = { title: '', zeroline: false, showgrid: false, showticklabels: false,
                    range: full.xaxis.range.slice(), autorange: false };
      lay.yaxis = { title: '', zeroline: false, showgrid: false, showticklabels: false,
                    range: full.yaxis.range.slice(), autorange: false };

      var tmp = document.createElement('div');
      tmp.style.cssText = 'position:fixed;left:-20000px;top:0;width:' + w + 'px;height:' + h + 'px;';
      document.body.appendChild(tmp);

      exportBtn.disabled = true;
      exportBtn.textContent = 'Preparing...';

      function done() {
        try { Plotly.purge(tmp); } catch (e) {}
        if (tmp.parentNode) { tmp.parentNode.removeChild(tmp); }
        exportBtn.disabled = false;
        exportBtn.textContent = 'Download map';
      }

      Plotly.newPlot(tmp, data, lay, { staticPlot: true, displayModeBar: false })
        .then(function() {
          return Plotly.downloadImage(tmp, {
            format: 'png', width: w, height: h, scale: factor, filename: 'topic_map'
          });
        })
        .then(done, function(err) { done(); console.error(err); });
    });

    // The toolbar camera is replaced by the export button above.
    var camStyle = document.createElement('style');
    camStyle.textContent = '.modebar-btn[data-title="Download plot as a png"]{display:none !important;}';
    document.head.appendChild(camStyle);

    el.style.position = 'relative';
    el.appendChild(bar);

    renderKey();
    render();
    applyLabels();
    applyLegendNames();
  }
}
)---"

plot_object <- htmlwidgets::onRender(
  plot_object,
  interactive_js,
  data = interactive_payload
)

plot_object
}


# ---- Charts over time (shared with chw_topic_results.R) -------------------------

TOPIC_PALETTE <- c(
  "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
  "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#17BECF",
  # ten more, in the same style (lighter and darker companions)
  "#A0CBE8", "#FFBE7D", "#8CD17D", "#B6992D", "#499894",
  "#D37295", "#6B6ECF", "#D4A6C8", "#D7B5A6", "#B5651D"
)
OTHER_COLOUR <- "#C9C9C9"
UNCLUSTERED_COLOUR <- "#6F6F6F"

# Year that is still incomplete (usually the current year). NA if none.
detect_partial_year <- function(papers, override = NA) {
  if (!is.null(override) && !is.na(override)) return(as.integer(override))
  
  years <- papers$doc_year[!is.na(papers$doc_year)]
  if (length(years) == 0L) return(NA_integer_)
  
  current <- as.integer(format(Sys.Date(), "%Y"))
  if (max(years) == current) current else NA_integer_
}


# n distinguishable colours; neighbouring bands get clearly different hues.
make_topic_palette <- function(n) {
  if (n <= length(TOPIC_PALETTE)) return(TOPIC_PALETTE[seq_len(n)])
  
  base <- scales::hue_pal(l = 62, c = 95)(n)
  gcd <- function(a, b) if (b == 0) a else gcd(b, a %% b)
  step <- ceiling(n / 3)
  while (gcd(step, n) != 1) step <- step + 1
  base[((seq_len(n) - 1) * step) %% n + 1]
}

topic_fills <- function(tt) {
  c(
    stats::setNames(make_topic_palette(tt$n_top), tt$group_levels[seq_len(tt$n_top)]),
    if ("Other topics" %in% tt$group_levels) c("Other topics" = OTHER_COLOUR),
    if ("Unclustered" %in% tt$group_levels) c("Unclustered" = UNCLUSTERED_COLOUR)
  )
}

prepare_topic_time <- function(papers, top_n = NULL, bin_years = 1L, partial_year = NA,
                               year_from = NULL, rank_basis = c("overall", "window"),
                               include_unclustered = FALSE, show_other = FALSE) {
  rank_basis <- match.arg(rank_basis)
  
  rank_source <- if (rank_basis == "window" && !is.null(year_from)) {
    papers %>% filter(!is.na(doc_year), doc_year >= year_from)
  } else {
    papers
  }
  
  ranked_ids <- rank_source %>%
    filter(topic_id != -1L) %>%
    count(topic_id, sort = TRUE) %>%
    pull(topic_id)
  
  top_ids <- if (is.null(top_n)) ranked_ids else utils::head(ranked_ids, top_n)
  shown_ids <- papers$topic_id[
    !is.na(papers$doc_year) & (is.null(year_from) | papers$doc_year >= (year_from %||% -Inf))
  ]
  has_other <- show_other && any(!(shown_ids %in% c(top_ids, -1L)))
  
  label_tbl <- papers %>%
    filter(topic_id %in% top_ids) %>%
    distinct(topic_id, topic_key, topic_label_short) %>%
    mutate(
      axis_label = paste0(topic_key, " · ", stringr::str_trunc(topic_label_short, 40)),
      rank = match(topic_id, top_ids)
    ) %>%
    arrange(rank)
  
  label_lookup <- stats::setNames(label_tbl$axis_label, as.character(label_tbl$topic_id))
  group_levels <- c(
    label_tbl$axis_label,
    if (has_other) "Other topics",
    if (include_unclustered) "Unclustered"
  )
  
  dated <- papers %>%
    filter(!is.na(doc_year), is.null(year_from) | doc_year >= (year_from %||% -Inf)) %>%
    filter(include_unclustered | topic_id != -1L) %>%
    filter(show_other | topic_id == -1L | topic_id %in% top_ids) %>%
    mutate(
      period_start = (doc_year %/% bin_years) * bin_years,
      group = case_when(
        topic_id == -1L ~ "Unclustered",
        topic_id %in% top_ids ~ unname(label_lookup[as.character(topic_id)]),
        TRUE ~ "Other topics"
      ),
      group = factor(group, levels = group_levels)
    )
  
  first_start <- if (is.null(year_from)) {
    min(dated$period_start)
  } else {
    (year_from %/% bin_years) * bin_years
  }
  
  all_starts <- seq(first_start, max(dated$period_start), by = bin_years)
  
  period_label <- function(start) {
    lab <- if (bin_years == 1L) {
      as.character(start)
    } else {
      sprintf("%d–%02d", start, (start + bin_years - 1L) %% 100L)
    }
    
    if (!is.na(partial_year)) {
      partial_start <- (partial_year %/% bin_years) * bin_years
      lab[start == partial_start] <- paste0(lab[start == partial_start], "*")
    }
    
    lab
  }
  
  period_levels <- period_label(all_starts)
  
  counts <- dated %>%
    count(period_start, group, name = "n", .drop = FALSE) %>%
    tidyr::complete(
      period_start = all_starts,
      group = factor(group_levels, levels = group_levels),
      fill = list(n = 0L)
    ) %>%
    mutate(period = factor(period_label(period_start), levels = period_levels))
  
  totals <- counts %>%
    group_by(period_start, period) %>%
    summarise(total = sum(n), .groups = "drop")
  
  list(
    counts = counts,
    totals = totals,
    group_levels = group_levels,
    n_top = length(top_ids),
    bin_years = bin_years,
    partial_marked = !is.na(partial_year),
    labels = label_tbl
  )
}


# 100% stacked AREA chart: each topic's share of the year's publications, drawn
# as smooth bands from left to right.
plot_topic_area_share <- function(tt, base_size = 12) {
  fills <- topic_fills(tt)
  
  d <- tt$counts %>%
    mutate(x = period_start + (tt$bin_years - 1) / 2)
  
  x_span <- max(d$x) - min(d$x)
  
  ggplot(d, aes(x = x, y = n, fill = group)) +
    geom_area(position = "fill", colour = "white", linewidth = 0.2) +
    scale_fill_manual(values = fills, name = NULL, drop = TRUE) +
    scale_x_continuous(
      breaks = scales::breaks_width(if (x_span > 25) 5 else 2),
      expand = c(0, 0)
    ) +
    scale_y_continuous(labels = scales::percent, expand = c(0, 0)) +
    labs(
      x = NULL,
      y = "Share of publications",
      caption = if (tt$partial_marked) "The most recent year is incomplete; shares are based on fewer papers." else NULL
    ) +
    theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      legend.position = "right",
      legend.text = element_text(size = base_size - 2),
      plot.caption = element_text(hjust = 0, colour = "grey35")
    ) +
    guides(fill = guide_legend(ncol = if (tt$n_top > 16) 2 else 1))
}





# ==============================================================================
# USER INTERFACE
# ==============================================================================

hint <- function(...) {
  tags$p(class = "text-muted small mb-2", ...)
}

STOPWORD_LANG_CHOICES <- c(
  "English" = "en", "Spanish" = "es", "Portuguese" = "pt", "French" = "fr",
  "German" = "de", "Italian" = "it", "Indonesian" = "id", "Dutch" = "nl",
  "Swahili" = "sw", "Hindi" = "hi", "Arabic" = "ar", "Russian" = "ru",
  "Chinese" = "zh", "Japanese" = "ja"
)

guide_ui <- tagList(
  tags$h5("What this app does"),
  tags$p(
    "It reads the titles and abstracts of many papers, groups papers that talk about similar things into ",
    tags$b("topics"), ", and draws a map where every dot is a paper. Papers close together on the map are ",
    "about similar things. It is a way to get an overview of a large body of literature before (or instead of) reading it all."
  ),
  tags$h5(class = "mt-4", "How to use it"),
  tags$ol(
    tags$li("Export your search results from one or more databases and upload the files (you can upload several at once)."),
    tags$li("Check the file summary: each file should show its database and how many papers have an abstract."),
    tags$li("Keep the default settings for a first run, and press ", tags$b("Build topic map"), "."),
    tags$li("Look at the map and at the Topics tab. If the topics feel too broad or too narrow, change one setting at a time and build again. Later runs are faster because the slowest step is saved.")
  ),
  tags$h5(class = "mt-4", "The four steps, in plain words"),
  bslib::accordion(
    open = FALSE,
    bslib::accordion_panel(
      "1  Reading the papers (embedding model)",
      tags$p("A computer cannot understand text the way we do. An ", tags$b("embedding model"), " is a language model that turns the title and abstract of each paper into a long list of numbers: a kind of fingerprint of its meaning. Papers about the same thing get similar fingerprints, even when they use different words (for example 'Pap smear' and 'cervical screening')."),
      tags$p("Long abstracts are read in overlapping pieces, and the pieces are averaged, so the whole abstract counts.")
    ),
    bslib::accordion_panel(
      "2  Drawing the map (UMAP)",
      tags$p("The fingerprints have hundreds of numbers, which nobody can picture. ", tags$b("UMAP"), " squeezes them down to two numbers per paper, the position of its dot on the map, while trying to keep similar papers close together."),
      tags$p("Distances between nearby dots are meaningful; distances between far-apart groups are only roughly meaningful. The axes have no units, so they are hidden.")
    ),
    bslib::accordion_panel(
      "3  Finding the topics (HDBSCAN)",
      tags$p(tags$b("HDBSCAN"), " looks for crowded areas of the map, the way you would spot neighbourhoods on a city map by where the houses cluster. Each crowded area becomes a topic."),
      tags$p("Papers in quiet areas between crowds are left ", tags$b("Unclustered"), ". That is normal and expected: they do not fit clearly in any one group. They are hidden on the map at first; use 'Show outliers' to see them.")
    ),
    bslib::accordion_panel(
      "4  Naming the topics (labels)",
      tags$p("Each topic is named after the terms that are most typical of its papers: common in that topic and rarer in the others. A term is a single word or a two-word phrase. Very common words ('the', 'of', 'study'...) are left out automatically in English, Spanish, Portuguese, French and other languages found in the abstracts."),
      tags$p("The names are a starting point. Always check them against the representative papers in the Topics tab, and rename topics in your own writing if a better name fits.")
    )
  ),
  tags$h5(class = "mt-4", "Using more than one database"),
  tags$ul(
    tags$li("Supported files: CSV or tab-delimited exports (Scopus, OpenAlex, Web of Science, Embase, Dimensions, Lens, LILACS/BVS, Zotero, PubMed CSV), Excel files, RIS files (from almost any database and from EndNote, Mendeley or Zotero), PubMed format (.txt / .nbib) and Web of Science plain text."),
    tags$li("Papers that appear in several files (same DOI, or the same title) are merged into one, keeping the most complete information from each copy. The Corpus tab shows how many papers came from each database."),
    tags$li("Not every database gives the same information. The app uses whatever is there: no years means no year slider; no citation counts means all dots have the same size."),
    tags$li("PubMed's CSV export has no abstracts. For PubMed, choose ", tags$b("Save > Format: PubMed"), " instead; it gives a .txt file with abstracts."),
    tags$li("Citation counts are not the same in every database (Scopus and Google Scholar count differently). When a paper comes from several databases, the highest count is kept.")
  ),
  tags$h5(class = "mt-4", "Using the map"),
  tags$ul(
    tags$li("Hover over a dot to read the paper's title and abstract; click it to open the paper (OpenAlex, DOI or PubMed page)."),
    tags$li("Click 'Show topic list' under the map, then click a topic to highlight it; click again or press Esc to clear."),
    tags$li("Use 'Labels' under the map to show labels for larger topics, all topics or none, to change the number of terms, and to change the text size."),
    tags$li("Use the year slider or the Play button to watch the field grow over time, and 'Colour by' to colour dots by year, citations, database or other information in your files.")
  ),
  tags$h5(class = "mt-4", "Good practice"),
  tags$ul(
    tags$li("Change one setting at a time, so you know what made the difference."),
    tags$li("Build the map with two or three different seeds. Topics that come back each time are robust; topics that appear only once are fragile."),
    tags$li("Report the settings you used. 'Settings used (CSV)' on the Map tab downloads them all.")
  )
)

ui <- bslib::page_sidebar(
  title = "Literature Topic Map",
  theme = bslib::bs_theme(version = 5, bootswatch = "flatly", primary = "#2c6e9b"),
  fillable = FALSE,

  sidebar = bslib::sidebar(
    width = 420,
    open = "desktop",

    # ---- Step 1: data --------------------------------------------------------------
    tags$h6(class = "text-uppercase text-muted mb-1", "1  Your papers"),
    fileInput(
      "file", NULL,
      multiple = TRUE,
      accept = c(".csv", ".tsv", ".txt", ".ris", ".nbib", ".xlsx", ".xls", ".zip", ".gz", "text/csv"),
      buttonLabel = "Browse...",
      placeholder = "Choose one or more files",
      width = "100%"
    ),
    uiOutput("workspace_ui"),
    uiOutput("files_ui"),

    # ---- Step 2: settings ------------------------------------------------------------
    tags$h6(class = "text-uppercase text-muted mt-3 mb-1", "2  Settings"),
    hint("The defaults work well for a first map. Each setting has a short explanation; the Guide tab has more."),

    bslib::accordion(
      id = "settings",
      open = FALSE,
      multiple = TRUE,

      bslib::accordion_panel(
        "Reading the papers (embedding model)",
        value = "model",
        hint("The model turns each title and abstract into a 'fingerprint' of its meaning, so the app can tell which papers are about similar things, even when they use different words."),
        selectizeInput(
          "model_id", "Model",
          choices = MODEL_CHOICES,
          selected = DEFAULT_MODEL,
          width = "100%",
          options = list(
            create = TRUE,
            placeholder = "Pick a model or type a Hugging Face ID"
          )
        ),
        uiOutput("model_note"),
        hint("Use a multilingual model if your abstracts are in several languages, or a biomedical one for clinical vocabulary. Bigger models can be better but are slower.")
      ),

      bslib::accordion_panel(
        "Drawing the map (UMAP)",
        value = "umap",
        hint("UMAP places every paper as a dot on a flat map, keeping similar papers close together."),
        sliderInput(
          "umap_n_neighbors", "Neighbourhood size (n_neighbors)",
          min = 2, max = 50, value = 10, step = 1, width = "100%"
        ),
        hint("How many similar papers each paper 'looks at' when it chooses where to sit. Like a zoom: small (5-10) is zoomed in, giving many small, tight groups; large (30-50) is zoomed out, giving fewer, broader groups.")
      ),

      bslib::accordion_panel(
        "Finding the topics (HDBSCAN)",
        value = "hdbscan",
        hint("HDBSCAN looks for crowded areas on the map; each crowd is a topic. Papers in the quiet areas between crowds are left 'Unclustered', which is normal."),
        sliderInput(
          "hdbscan_min_cluster_size", "Minimum topic size (min_cluster_size)",
          min = 5, max = 150, value = 15, step = 1, width = "100%"
        ),
        hint("The smallest number of papers that can count as a topic. Lower gives more, smaller topics; higher gives fewer, bigger ones. About 1% of your papers is a good start (15 for 1,500 papers)."),
        sliderInput(
          "hdbscan_min_samples", "Strictness (min_samples)",
          min = 1, max = 40, value = 5, step = 1, width = "100%"
        ),
        hint("How crowded an area must be to count. Low is relaxed: more papers get a topic. High is strict: only papers in very dense areas get one, and more are left Unclustered. If too many papers are Unclustered, lower this."),
        radioButtons(
          "hdbscan_method", "Kind of topics (cluster_selection_method)",
          choices = c(
            "eom: fewer, broader topics" = "eom",
            "leaf: more, narrower topics" = "leaf"
          ),
          selected = "eom"
        ),
        hint("eom is like the chapters of a textbook, leaf like the sections inside them. Start with eom; try leaf if you get one or two giant topics.")
      ),

      bslib::accordion_panel(
        "Naming the topics (labels)",
        value = "labels",
        sliderInput(
          "label_terms", "Terms in each topic name",
          min = 1, max = 5, value = 2, step = 1, width = "100%"
        ),
        hint("Each topic is named after its most typical terms. A term is a word or a two-word phrase, such as 'cervical cancer'. 1-2 terms keep the map easy to read. You can also change this under the map."),
        textAreaInput(
          "label_exclude_terms", "Words to remove from the names (comma-separated)",
          value = "", rows = 2, width = "100%",
          placeholder = "e.g. community health worker, training, study"
        ),
        hint("Words found in almost every paper, like your own search terms, say nothing about how the topics differ. Type them here and the next best term takes their place. Plurals are removed too."),
        hint("Both label settings apply with 'Update labels only', without building the map again.")
      ),

      bslib::accordion_panel(
        "Repeating a result (seed)",
        value = "seed",
        numericInput("seed", "Random seed", 42, min = 1, width = "100%"),
        hint("Drawing the map involves some randomness, like shuffling cards. The seed fixes the shuffle: the same files, settings and seed always give the same map. Keep it to reproduce a result; change it to check that your topics are not a fluke of one layout.")
      )
    ),

    # ---- Run ---------------------------------------------------------------------
    div(
      class = "mt-3 d-grid gap-2",
      actionButton(
        "run", "Build topic map",
        icon = icon("play"), class = "btn-primary btn-lg"
      ),
      actionButton(
        "update_map", "Update labels only (fast)",
        icon = icon("rotate"), class = "btn-outline-secondary"
      )
    )
  ),

  uiOutput("env_banner"),
  uiOutput("value_boxes"),

  bslib::navset_card_tab(
    id = "main_tabs",
    full_screen = TRUE,

    bslib::nav_panel(
      "Map",
      uiOutput("downloads_ui"),
      uiOutput("map_frame")
    ),
    bslib::nav_panel(
      "Corpus",
      uiOutput("corpus_summary"),
      fluidRow(
        column(3, tags$h6("Database"), DT::DTOutput("corpus_database")),
        column(3, tags$h6("Document type"), DT::DTOutput("corpus_type")),
        column(3, tags$h6("Country"), DT::DTOutput("corpus_country")),
        column(3, tags$h6("Language"), DT::DTOutput("corpus_language"))
      ),
      div(class = "mt-3", downloadButton("dl_corpus", "Download tables (CSV)", class = "btn-sm btn-outline-primary"))
    ),
    bslib::nav_panel(
      "Topics",
      hint("One row per topic. '% of papers' is the share of all papers (Unclustered included). Representative papers are the ones closest to the centre of the topic: read them to check that the name fits."),
      div(
        class = "mb-2",
        downloadButton("dl_topics", "Download table (CSV)", class = "btn-sm btn-outline-primary")
      ),
      DT::DTOutput("topics_tbl")
    ),
    bslib::nav_panel(
      "Topics over time",
      hint("Each coloured band is a topic's share of the papers published that year; the bands always add up to 100%. Needs publication years in your files."),
      fluidRow(
        column(3, uiOutput("ts_controls")),
        column(9, plotOutput("ts_plot", height = "560px"))
      )
    ),
    bslib::nav_panel(
      "Publication growth",
      hint("Papers per year, overall and for the topics you pick. Needs publication years in your files."),
      fluidRow(
        column(3, uiOutput("pg_controls")),
        column(
          9,
          plotly::plotlyOutput("pg_plot", height = "420px"),
          uiOutput("pg_note")
        )
      ),
      tags$h6(class = "mt-3", "Topics shown, with the words describing them"),
      DT::DTOutput("pg_words")
    ),
    bslib::nav_panel(
      "Papers",
      hint("Click a title to open the paper. Use the boxes under the headers to filter."),
      DT::DTOutput("papers_tbl")
    ),
    bslib::nav_panel(
      "Run log",
      verbatimTextOutput("log_text")
    ),
    bslib::nav_panel(
      "Guide",
      guide_ui
    )
  )
)



# ==============================================================================
# SERVER
# ==============================================================================

PRESETS <- list(
  broad    = list(umap = 15L, size = 40L, samples = 10L, method = "eom"),
  balanced = list(umap = 10L, size = 15L, samples = 5L,  method = "eom"),
  fine     = list(umap = 10L, size = 10L, samples = 3L,  method = "leaf")
)

COLMAP_SPEC <- list(
  title     = list(label = "Title",          required = TRUE,
                   cand = c("title", "display_name", "article title", "document title")),
  abstract  = list(label = "Abstract",       required = TRUE,
                   cand = c("abstract", "summary", "description")),
  year      = list(label = "Year",           required = FALSE,
                   cand = c("year", "publication_year", "pub year", "py")),
  citations = list(label = "Citation count", required = FALSE,
                   cand = c("citation count", "cited_by_count", "citations", "times cited", "cited by")),
  author    = list(label = "Authors",        required = FALSE,
                   cand = c("author", "authors", "au")),
  country   = list(label = "Country",        required = FALSE,
                   cand = c("authorships.countries", "country", "countries")),
  doctype   = list(label = "Document type",  required = FALSE,
                   cand = c("type", "document type", "doc type", "publication type", "dt")),
  language  = list(label = "Language",       required = FALSE,
                   cand = c("language", "la")),
  keywords  = list(label = "Keywords",       required = FALSE,
                   cand = c("keyword", "keywords", "de")),
  doi       = list(label = "DOI",            required = FALSE,
                   cand = c("doi"))
)

# After merging, every file has the same standard column names.
STD_COLMAP <- list(
  title = "Title", abstract = "Abstract", year = "Year", citations = "Citations",
  author = "Authors", country = "Country", doctype = "Document type",
  language = "Language", keywords = "Keywords", doi = "DOI", pmid = "PMID"
)

# Columns offered in the map's 'Colour by' menu when they have information.
COLOUR_BY_COLUMNS <- c(
  "Database", "Document type", "Open access", "Study design", "Domain",
  "Field", "Language"
)

split_terms <- function(x) {
  parts <- trimws(unlist(strsplit(as.character(x %||% ""), "[,;\n]+")))
  parts[nzchar(parts)]
}

zip_directory <- function(dir, zipfile) {
  files <- list.files(dir, all.files = FALSE, no.. = TRUE)
  
  if (requireNamespace("zip", quietly = TRUE)) {
    zip::zipr(zipfile = zipfile, files = files, root = dir)
  } else {
    old <- setwd(dir)
    on.exit(setwd(old), add = TRUE)
    status <- utils::zip(zipfile, files = files, flags = "-r9Xq")
    
    if (!identical(as.integer(status), 0L)) {
      stop("Could not create a zip file. Install the 'zip' package: install.packages(\"zip\")")
    }
  }
  
  invisible(zipfile)
}

can_self_contain <- function() {
  isTRUE(tryCatch(rmarkdown::pandoc_available(), error = function(e) FALSE))
}


# ---- Corpus description helpers --------------------------------------------------

LANGUAGE_NAMES <- c(
  en = "English", es = "Spanish", pt = "Portuguese", fr = "French", de = "German",
  it = "Italian", nl = "Dutch", id = "Indonesian", ru = "Russian", zh = "Chinese",
  ja = "Japanese", ko = "Korean", ar = "Arabic", hi = "Hindi", bn = "Bengali",
  sw = "Swahili", tr = "Turkish", pl = "Polish", sv = "Swedish", no = "Norwegian",
  da = "Danish", fi = "Finnish", cs = "Czech", hu = "Hungarian", ro = "Romanian",
  el = "Greek", he = "Hebrew", fa = "Persian", ur = "Urdu", th = "Thai",
  vi = "Vietnamese", ms = "Malay", uk = "Ukrainian", ca = "Catalan", ne = "Nepali",
  am = "Amharic", fil = "Filipino", und = "Undetermined"
)

# Counts papers per category. Each paper is counted once per category; with
# multi = TRUE a paper can belong to several categories (e.g. several countries).
# Percentages are shares of ALL papers in the corpus.
tally_categories <- function(x, n_total, multi = FALSE, empty = "Not reported") {
  x <- as.character(x)
  x[is.na(x)] <- ""
  
  parts <- if (multi) {
    lapply(strsplit(x, "[|;]"), function(p) {
      p <- trimws(p)
      unique(p[nzchar(p)])
    })
  } else {
    lapply(x, function(s) {
      s <- trimws(sub("[|;].*$", "", s))
      if (nzchar(s)) s else character(0)
    })
  }
  
  vals <- unlist(parts, use.names = FALSE)
  n_missing <- sum(lengths(parts) == 0L)
  
  out <- if (length(vals) > 0L) {
    tibble(value = vals) %>% count(value, sort = TRUE, name = "papers")
  } else {
    tibble(value = character(), papers = integer())
  }
  
  if (n_missing > 0L) {
    out <- bind_rows(out, tibble(value = empty, papers = n_missing))
  }
  
  out %>%
    mutate(pct = round(100 * papers / max(n_total, 1L), 1))
}

pretty_doc_type <- function(x) {
  x <- stringr::str_replace_all(x, "[-_]+", " ")
  stringr::str_to_sentence(x)
}

pretty_country <- function(x) {
  is_code <- grepl("^[A-Za-z]{2}$", x)
  if (!any(is_code) || !requireNamespace("countrycode", quietly = TRUE)) return(x)
  
  nm <- suppressWarnings(
    countrycode::countrycode(toupper(x[is_code]), "iso2c", "country.name", warn = FALSE)
  )
  x[is_code] <- ifelse(is.na(nm), x[is_code], nm)
  x
}

LANGUAGE_NAMES3 <- c(
  eng = "English", spa = "Spanish", por = "Portuguese", fre = "French",
  fra = "French", ger = "German", deu = "German", ita = "Italian",
  dut = "Dutch", nld = "Dutch", ind = "Indonesian", rus = "Russian",
  chi = "Chinese", zho = "Chinese", jpn = "Japanese", kor = "Korean",
  ara = "Arabic", tur = "Turkish", pol = "Polish", swe = "Swedish",
  per = "Persian", fas = "Persian", heb = "Hebrew", hin = "Hindi"
)

# Codes ("en", "eng") and names in any case ("ENGLISH") -> "English"
pretty_language <- function(x) {
  key <- tolower(trimws(x))
  nm <- unname(LANGUAGE_NAMES[key])
  nm3 <- unname(LANGUAGE_NAMES3[key])
  nm <- ifelse(is.na(nm), nm3, nm)
  ifelse(is.na(nm), stringr::str_to_title(x), nm)
}

# Wrap the original map code (viz_df -> interactive plotly widget)
server <- function(input, output, session) {
  
  cache <- new.env(parent = emptyenv())
  res <- reactiveVal(NULL)
  map_info <- reactiveVal(NULL)
  log_lines <- reactiveVal(character())
  
  add_log <- function(...) {
    msg <- paste0(...)
    stamped <- paste0(format(Sys.time(), "%H:%M:%S"), "  ", msg)
    log_lines(c(isolate(log_lines()), stamped))
    invisible(NULL)
  }
  
  # ---- Data: one or more files, merged into one table ---------------------------

  output$workspace_ui <- renderUI({
    if (!nzchar(WORKSPACE_DIR)) return(NULL)
    input$refresh_ws
    files <- list_workspace_files()
    keep <- intersect(isolate(input$ws_files), unname(files))
    tags$details(
      class = "mb-2",
      open = if (length(files) > 0L) NA else NULL,
      tags$summary(class = "small fw-semibold", "Large files: use files from your codespace"),
      hint(
        "If a file is too large to upload above, go to the code-editor tab, drag the file into the ",
        "file list on the left (EXPLORER), come back here, click 'Refresh the list' and pick it below. ",
        "There is no size limit this way."
      ),
      selectizeInput(
        "ws_files", NULL,
        choices = files, selected = keep, multiple = TRUE, width = "100%",
        options = list(placeholder = if (length(files)) "Pick one or more files" else "No files found yet")
      ),
      actionLink("refresh_ws", "Refresh the list")
    )
  })
  
  has_files <- function() !is.null(input$file) || length(input$ws_files) > 0L
  
  selected_files <- reactive({
    paths <- character()
    names <- character()
    if (!is.null(input$file)) {
      paths <- c(paths, input$file$datapath)
      names <- c(names, input$file$name)
    }
    if (length(input$ws_files) > 0L) {
      paths <- c(paths, input$ws_files)
      names <- c(names, basename(input$ws_files))
    }
    req(length(paths) > 0L)
    ex <- expand_compressed(paths, names)
    data.frame(name = ex$names, datapath = ex$paths, stringsAsFactors = FALSE)
  })
  
  file_list <- reactive({
    f <- selected_files()

    withProgress(message = "Reading the files", value = 0, {
      lapply(seq_len(nrow(f)), function(i) {
        setProgress(value = (i - 1) / nrow(f), detail = f$name[i])

        out <- tryCatch(
          read_any_file(f$datapath[i], name = f$name[i]),
          error = function(e) list(error = conditionMessage(e))
        )

        out$name <- f$name[i]

        if (is.null(out$error)) {
          if (nrow(out$data) == 0L) {
            out$error <- "No papers were found in this file."
          } else {
            out$fields <- detect_fields(names(out$data))
            out$database <- guess_database(out$data, out$format, f$name[i])
          }
        }

        out
      })
    })
  })

  FORMAT_NAMES <- c(
    delimited = "table (CSV / tab-delimited)", excel = "Excel", ris = "RIS",
    medline = "PubMed format", wos_plain = "Web of Science plain text"
  )

  output$files_ui <- renderUI({
    if (!has_files()) {
      return(hint(
        "Export your search results and upload them here: Scopus, PubMed, Web of Science, OpenAlex, Embase, ",
        "LILACS, Dimensions, Lens, or a RIS file from Zotero, EndNote or Mendeley. ",
        "To use several databases, select all the files together in the file window (hold Ctrl or Cmd). ",
        "Zipped files (.zip, .gz) are fine and upload faster. ",
        "Each paper needs a title; an abstract gives much better topics."
      ))
    }

    fl <- file_list()

    cards <- lapply(seq_along(fl), function(i) {
      x <- fl[[i]]

      if (!is.null(x$error)) {
        return(div(
          class = "alert alert-danger py-2 small mb-2",
          tags$b(x$name), ": ", x$error
        ))
      }

      d <- x$data
      fields <- x$fields

      share <- function(field) {
        col <- fields[[field]]
        if (!nzchar(col)) return(0)
        v <- d[[col]]
        mean(!is.na(v) & nzchar(trimws(as.character(v))))
      }

      found <- names(fields)[nzchar(fields)]
      abstract_share <- share("Abstract")

      warning_line <- if (!nzchar(fields[["Title"]])) {
        div(class = "text-danger", "No title column was found: choose it under 'Check the columns'.")
      } else if (abstract_share == 0) {
        div(
          class = "text-warning-emphasis",
          "No abstracts in this file: its papers are grouped on titles only. ",
          if (identical(x$database, "PubMed")) "For PubMed, export with Save > Format: PubMed to get abstracts."
        )
      }

      cols <- names(d)

      selectors <- lapply(EDITABLE_FIELDS, function(field) {
        selectInput(
          paste0("fld_", i, "_", field), field,
          choices = c("(none)" = "", cols),
          selected = fields[[field]],
          width = "100%"
        )
      })

      div(
        class = "border rounded p-2 mb-2 small",
        div(class = "fw-semibold text-truncate", title = x$name, x$name),
        div(
          class = "text-muted",
          sprintf(
            "%s papers · %s · abstracts for %.0f%%",
            format(nrow(d), big.mark = ","),
            FORMAT_NAMES[[x$format]] %||% x$format,
            100 * abstract_share
          )
        ),
        div(
          class = "text-muted",
          "Information found: ", paste(found, collapse = ", ")
        ),
        warning_line,
        textInput(paste0("db_", i), "Database name", value = x$database, width = "100%"),
        tags$details(
          tags$summary("Check the columns"),
          hint("These were matched automatically. Change one only if it is wrong."),
          selectors
        )
      )
    })

    tagList(cards, uiOutput("merge_summary"))
  })

  combined_now <- reactive({
    fl <- file_list()

    tables <- lapply(seq_along(fl), function(i) {
      x <- fl[[i]]
      if (!is.null(x$error)) return(NULL)

      fields <- x$fields
      for (field in EDITABLE_FIELDS) {
        chosen <- input[[paste0("fld_", i, "_", field)]]
        if (!is.null(chosen)) fields[[field]] <- chosen
      }

      db <- input[[paste0("db_", i)]]
      db <- if (is.null(db) || !nzchar(trimws(db))) x$database else trimws(db)

      harmonise_records(x$data, fields, db, x$name, x$format)
    })

    tables <- Filter(Negate(is.null), tables)
    req(length(tables) > 0L)

    m <- merge_records(tables)
    m$per_file <- vapply(tables, nrow, integer(1))
    m
  })

  # Wait until typing has stopped before merging again.
  combined <- debounce(combined_now, 700)

  output$merge_summary <- renderUI({
    m <- combined()
    n <- nrow(m$records)

    div(
      class = "alert alert-success py-2 small mb-2",
      if (length(m$per_file) > 1L || m$n_merged > 0L) {
        sprintf(
          "%s records read; %s duplicates merged; %s unique papers.",
          format(m$n_before, big.mark = ","),
          format(m$n_merged, big.mark = ","),
          format(n, big.mark = ",")
        )
      } else {
        sprintf("%s papers ready.", format(n, big.mark = ","))
      },
      if (n < 15L) tags$div(class = "text-danger", "At least 15 papers are needed.")
    )
  })

  # ---- Small reactive helpers ---------------------------------------------------------
  
  output$model_note <- renderUI({
    row <- MODEL_CATALOG[MODEL_CATALOG$id == (input$model_id %||% ""), , drop = FALSE]
    
    if (nrow(row) == 1L) {
      hint(row$note)
    } else {
      hint(
        "Custom model: any sentence-transformers compatible Hugging Face ID. ",
        "It is downloaded the first time it is used."
      )
    }
  })
  
  output$env_banner <- renderUI({
    if (!is.null(PY_SETUP_ERROR)) {
      div(
        class = "alert alert-danger",
        tags$b(sprintf("The Python environment '%s' was not found.", VENV_NAME)),
        tags$p(class = "mb-1", "Create it once in R, then restart the app:"),
        tags$pre(
          class = "mb-1",
          paste0(
            "reticulate::virtualenv_create(\"", VENV_NAME, "\")\n",
            "reticulate::virtualenv_install(\"", VENV_NAME, "\", c(\n",
            "  \"sentence-transformers\", \"bertopic\", \"hdbscan\",\n",
            "  \"umap-learn\", \"scikit-learn\"))"
          )
        ),
        tags$small(PY_SETUP_ERROR)
      )
    } else if (length(PY_MISSING_MODULES) > 0L) {
      div(
        class = "alert alert-warning",
        tags$b("Some Python modules are missing: "),
        paste(PY_MISSING_MODULES, collapse = ", "),
        tags$p(
          class = "mb-0",
          "Install them in the '", VENV_NAME, "' environment with ",
          tags$code("reticulate::virtualenv_install()"), " and restart the app."
        )
      )
    } else {
      NULL
    }
  })
  
  # ---- Collect settings -----------------------------------------------------------------
  
  collect_map_cfg <- function() {
    n_terms <- as.integer(input$label_terms %||% 2L)
    
    list(
      map_title = "Literature Topic Map",
      color_columns = COLOUR_BY_COLUMNS,
      show_small_labels = FALSE,
      remove_outliers_from_map = FALSE,
      fix_map_range = FALSE,
      label_short_terms = n_terms,
      label_max_terms = n_terms,
      label_exclude_terms = split_terms(input$label_exclude_terms),
      label_exclude_loose = TRUE,
      label_min_distance = 1.2,
      jitter_frac = 0.01
    )
  }
  
  # Only the settings in the sidebar can be changed by users. Everything else
  # uses the fixed values below.
  collect_cfg <- function() {
    c(
      list(
        model_id = input$model_id %||% DEFAULT_MODEL,
        max_length = recommended_max_len(input$model_id %||% DEFAULT_MODEL),
        chunk = TRUE,
        chunk_stride = 10L,
        # Smaller batches on a server use much less memory (a little slower).
        embedding_batch_n = if (IS_HOSTED) 16L else 64L,
        document_batch_n = if (IS_HOSTED) 100L else 500L,
        
        umap_n_neighbors = as.integer(input$umap_n_neighbors %||% 10L),
        hdbscan_min_cluster_size = as.integer(input$hdbscan_min_cluster_size %||% 15L),
        hdbscan_min_samples = as.integer(input$hdbscan_min_samples %||% 5L),
        hdbscan_method = input$hdbscan_method %||% "eom",
        
        outlier_strategy = "keep",
        outlier_threshold = 0.1,
        outlier_embedding_threshold = 0.5,
        
        top_n_words = 15L,
        exclude_from_topic_words = TRUE,
        ngram_range = c(1L, 2L),
        min_df = 2L,
        generic_terms = character(0),
        use_keybert = TRUE,
        keybert_repr_docs = 5L,
        keybert_samples = 500L,
        keybert_candidate_words = 100L,
        
        stopwords_auto = TRUE,
        stopword_langs = c("en", "es", "pt", "fr"),
        extra_stopwords = character(0),
        min_language_docs = 10L,
        
        seed = as.integer(input$seed %||% 42),
        drop_empty_abstract = FALSE,
        resolve_openalex = FALSE,
        openalex_mailto = ""
      ),
      collect_map_cfg()
    )
  }
  
  collect_colmap <- function() STD_COLMAP
  
  # ---- Map files -----------------------------------------------------------------------------
  
  make_map_files <- function(viz_df, records_raw, cfg) {
    widget <- build_map(viz_df, records_raw, cfg)
    
    dir <- file.path(
      tempdir(),
      paste0("map_", format(Sys.time(), "%H%M%S"), "_", sample.int(1e6, 1L))
    )
    dir.create(dir, recursive = TRUE)
    
    htmlwidgets::saveWidget(
      widget,
      file = file.path(dir, "index.html"),
      selfcontained = FALSE,
      libdir = "lib",
      title = cfg$map_title
    )
    
    prefix <- basename(dir)
    shiny::addResourcePath(prefix, dir)
    
    old <- isolate(map_info())
    if (!is.null(old)) {
      try(shiny::removeResourcePath(old$prefix), silent = TRUE)
      unlink(old$dir, recursive = TRUE, force = TRUE)
    }
    
    list(dir = dir, prefix = prefix, widget = widget)
  }
  
  session$onSessionEnded(function() {
    info <- isolate(map_info())
    if (!is.null(info)) unlink(info$dir, recursive = TRUE, force = TRUE)
  })
  
  # ---- Run ----------------------------------------------------------------------------------------
  
  observeEvent(input$run, {
    if (!has_files()) {
      showNotification("Upload at least one file first.", type = "warning")
      return()
    }
    
    merged <- tryCatch(combined(), error = function(e) NULL)
    d <- if (!is.null(merged)) merged$records else NULL
    
    if (is.null(d) || nrow(d) == 0L) {
      showNotification("No papers could be read from the files.", type = "warning")
      return()
    }
    
    if (!is.null(PY_SETUP_ERROR) || length(PY_MISSING_MODULES) > 0L) {
      showNotification(
        "The Python environment is not ready - see the message at the top of the page.",
        type = "error", duration = 10
      )
      return()
    }
    
    colmap <- collect_colmap()
    cfg <- collect_cfg()
    
    if (all(is.na(d$Abstract))) {
      showNotification(
        "None of the papers has an abstract, so topics are based on titles only.",
        type = "warning", duration = 10
      )
    }
    
    if (!nzchar(cfg$model_id %||% "")) {
      showNotification("Choose an embedding model.", type = "warning")
      return()
    }
    
    log_lines(character())
    t0 <- Sys.time()
    
    add_log(sprintf(
      "Files: %s. %d records read, %d duplicates merged, %d unique papers.",
      paste(unique(unlist(strsplit(d$Database, "; "))), collapse = ", "),
      merged$n_before, merged$n_merged, nrow(d)
    ))
    
    run_stage <- function(value, msg, expr) {
      setProgress(value = value, message = msg, detail = "")
      add_log(msg)
      
      result <- NULL
      
      captured <- utils::capture.output(
        {
          result <- withCallingHandlers(
            expr,
            message = function(m) {
              cat(conditionMessage(m))
              invokeRestart("muffleMessage")
            }
          )
        },
        type = "output"
      )
      
      captured <- captured[nzchar(trimws(captured))]
      
      if (length(captured) > 0L) {
        add_log("   ", utils::tail(captured, 12L))
      }
      
      result
    }
    
    ok <- tryCatch(
      {
        withProgress(message = "Starting", value = 0, {
          
          records_raw <- d
          
          if (PY_ON_DEMAND && !reticulate::py_available()) {
            run_stage(
              0.02,
              "Setting up Python on the server (only after the app has restarted; this can take 5-10 minutes)",
              {
                invisible(reticulate::import("bertopic"))
                invisible(reticulate::import("sentence_transformers"))
              }
            )
          }
          
          if (isTRUE(cfg$drop_empty_abstract)) {
            ab <- as.character(records_raw[[colmap$abstract]])
            keep <- !is.na(ab) & nzchar(trimws(ab))
            add_log(sprintf("Skipping %d papers without an abstract.", sum(!keep)))
            records_raw <- records_raw[keep, , drop = FALSE]
          }
          
          data <- run_stage(0.05, "Preparing the papers", {
            prepare_dataset(records_raw, colmap, cfg, add_log)
          })
          
          if (data$n < 15L) {
            stop("At least 15 papers are needed; only ", data$n, " were found.")
          }
          
          if (cfg$umap_n_neighbors >= data$n) {
            stop(
              "'Neighbourhood size' (", cfg$umap_n_neighbors,
              ") must be smaller than the number of papers (", data$n, ")."
            )
          }
          
          if (cfg$hdbscan_min_cluster_size * 2L > data$n) {
            add_log(
              "Warning: 'Minimum topic size' is large compared with the number of papers."
            )
          }
          
          sw <- run_stage(0.10, "Choosing stopwords", {
            choose_stopwords(data$texts, cfg, add_log)
          })
          data$languages <- sw$languages
          
          emb <- run_stage(0.15, "Embedding the papers", {
            compute_embeddings(data, cfg, add_log)
          })
          
          umap_key <- make_hash(list(
            emb$key, cfg$umap_n_neighbors, cfg$seed
          ))
          
          if (identical(cache$umap_key, umap_key) && !is.null(cache$topic_model)) {
            add_log("UMAP reused from the previous run (same embeddings and neighbourhood size).")
            setProgress(value = 0.55, message = "Reusing the UMAP reduction")
          } else {
            cache$umap_key <- NULL
            cache$topic_model <- NULL
            
            cache$topic_model <- run_stage(0.35, "Reducing dimensions (UMAP)", {
              fit_umap_stage(data, emb$result$embeddings, cfg, sw$stopwords, add_log)
            })
            cache$umap_key <- umap_key
          }
          
          desc <- run_stage(0.60, "Finding topics (HDBSCAN)", {
            cluster_and_describe(
              cache$topic_model, data, emb$result$embeddings, cfg, sw$stopwords,
              st_model_fn = function() get_st_model(cfg$model_id, cfg$max_length),
              log = add_log
            )
          })
          
          out <- run_stage(0.80, "Labelling topics", {
            assemble_results(cache$topic_model, desc, data, emb$result, cfg, add_log)
          })
          
          info <- run_stage(0.90, "Drawing the map", {
            make_map_files(out$viz_df, records_raw, cfg)
          })
          
          elapsed <- fmt_secs(t0)
          
          add_log(sprintf(
            "Done in %s: %d papers, %d topics, %d Unclustered.",
            elapsed, data$n, out$n_topics, out$n_unclustered
          ))
          
          map_info(info)
          
          res(list(
            viz_df = out$viz_df,
            records_raw = records_raw,
            topic_summary = out$topic_summary,
            topic_terms_df = out$topic_terms_df,
            cfg = cfg,
            colmap = colmap,
            n_docs = data$n,
            n_topics = out$n_topics,
            n_unclustered = out$n_unclustered,
            elapsed = elapsed,
            embeddings_cached = emb$from_cache,
            stopword_languages = sw$used
          ))
          
          setProgress(value = 1, message = "Done")
        })
        
        TRUE
      },
      error = function(e) {
        add_log("ERROR: ", conditionMessage(e))
        
        showModal(modalDialog(
          title = "The run stopped",
          tags$p(conditionMessage(e)),
          tags$small(class = "text-muted", "More detail is in the 'Run log' tab."),
          easyClose = TRUE,
          footer = modalButton("Close")
        ))
        
        FALSE
      }
    )
    
    if (isTRUE(ok)) {
      bslib::nav_select("main_tabs", "Map", session = session)
    }
  })
  
  # ---- Update the map only ---------------------------------------------------------------
  
  observeEvent(input$update_map, {
    r <- res()
    
    if (is.null(r)) {
      showNotification("Build the topic map first.", type = "warning")
      return()
    }
    
    cfg <- utils::modifyList(r$cfg, collect_map_cfg())
    
    # Labels are rebuilt from the stored topic words, so term count and
    # excluded words can be changed here without re-running the model.
    r <- relabel_results(r, cfg)
    
    ok <- tryCatch(
      {
        withProgress(message = "Updating the map", value = 0.5, {
          info <- make_map_files(r$viz_df, r$records_raw, cfg)
          map_info(info)
        })
        TRUE
      },
      error = function(e) {
        add_log("ERROR while updating the map: ", conditionMessage(e))
        showNotification(
          paste("Could not update the map:", conditionMessage(e)),
          type = "error", duration = 10
        )
        FALSE
      }
    )
    
    if (isTRUE(ok)) {
      r$cfg <- cfg
      res(r)
      add_log("Topic names updated.")
      bslib::nav_select("main_tabs", "Map", session = session)
    }
  })
  
  # ---- Outputs -----------------------------------------------------------------------------------------
  
  output$value_boxes <- renderUI({
    r <- res()
    if (is.null(r)) return(NULL)
    
    pct <- 100 * r$n_unclustered / max(r$n_docs, 1L)
    
    bslib::layout_columns(
      fill = FALSE,
      col_widths = c(3, 3, 3, 3),
      bslib::value_box("Papers", format(r$n_docs, big.mark = ","), theme = "primary"),
      bslib::value_box("Topics", r$n_topics, theme = "success"),
      bslib::value_box(
        "Unclustered",
        sprintf("%s (%.0f%%)", format(r$n_unclustered, big.mark = ","), pct),
        theme = "secondary"
      ),
      bslib::value_box("Run time", r$elapsed, theme = "info")
    )
  })
  
  output$map_frame <- renderUI({
    info <- map_info()
    
    if (is.null(info)) {
      return(div(
        class = "text-center text-muted py-5",
        tags$h4("Your map will appear here"),
        tags$p("Upload a CSV, adjust the settings if you like, and press ", tags$b("Build topic map"), ".")
      ))
    }
    
    tags$iframe(
      src = paste0(info$prefix, "/index.html"),
      title = "Topic map",
      style = "width:100%; height:80vh; border:0;"
    )
  })
  
  output$downloads_ui <- renderUI({
    req(res())
    
    div(
      class = "d-flex flex-wrap gap-2 mb-2",
      downloadButton("dl_map", if (can_self_contain()) "Map (HTML)" else "Map (zip)", class = "btn-sm btn-outline-primary"),
      downloadButton("dl_papers", "Papers + topics (CSV)", class = "btn-sm btn-outline-primary"),
      downloadButton("dl_topics", "Topic summary (CSV)", class = "btn-sm btn-outline-primary"),
      downloadButton("dl_terms", "Topic words (CSV)", class = "btn-sm btn-outline-primary"),
      downloadButton("dl_settings", "Settings used (CSV)", class = "btn-sm btn-outline-primary")
    )
  })
  
  topics_export_df <- reactive({
    r <- req(res())
    
    r$topic_summary %>%
      transmute(
        Topic = topic_key,
        Label = topic_label_full,
        Papers = n_documents,
        `% of papers` = round(100 * n_documents / max(r$n_docs, 1L), 1),
        `Top words` = top_terms
      )
  })
  
  output$dl_topics <- downloadHandler(
    filename = function() "topics_table.csv",
    content = function(file) {
      # write_excel_csv adds a UTF-8 marker so Excel and Word show accents correctly
      readr::write_excel_csv(topics_export_df(), file)
    }
  )
  
  output$topics_tbl <- DT::renderDT({
    r <- req(res())
    
    df <- r$topic_summary %>%
      transmute(
        Topic = topic_key,
        Label = topic_label_full,
        Papers = n_documents,
        `% of papers` = round(100 * n_documents / max(r$n_docs, 1L), 1),
        `Top words` = top_terms,
        `Representative papers` = paste(
          representative_title_1,
          representative_title_2,
          representative_title_3,
          sep = "  |  "
        )
      )
    
    DT::datatable(
      df,
      rownames = FALSE,
      selection = "none",
      options = list(pageLength = 15, scrollX = TRUE)
    )
  })
  
  output$papers_tbl <- DT::renderDT({
    r <- req(res())
    v <- r$viz_df
    
    safe_url <- gsub("\"", "%22", v$openalex_url, fixed = TRUE)
    
    title_html <- ifelse(
      nzchar(v$openalex_url),
      sprintf(
        "<a href=\"%s\" target=\"_blank\" rel=\"noopener\">%s</a>",
        safe_url,
        escape_html(v$doc_title)
      ),
      escape_html(v$doc_title)
    )
    
    df <- data.frame(
      Title = title_html,
      Year = v$doc_year,
      `Cited by` = v$cited_by,
      Topic = factor(escape_html(v$topic_legend)),
      Authors = escape_html(stringr::str_trunc(v$doc_author, 80)),
      check.names = FALSE,
      stringsAsFactors = FALSE
    )
    
    DT::datatable(
      df,
      escape = FALSE,
      rownames = FALSE,
      filter = "top",
      options = list(pageLength = 15, scrollX = TRUE)
    )
  })
  
  output$log_text <- renderText({
    lines <- log_lines()
    
    if (length(lines) == 0L) {
      "Nothing has been run yet."
    } else {
      paste(lines, collapse = "\n")
    }
  })
  
  # ---- Corpus description ---------------------------------------------------------------------------------
  
  corpus_tables <- reactive({
    r <- req(res())
    v <- r$viz_df
    raw <- r$records_raw
    n <- nrow(v)
    cm <- r$colmap
    
    col_of <- function(key) {
      cn <- cm[[key]] %||% ""
      if (nzchar(cn) && cn %in% names(raw) && any(!is.na(raw[[cn]]))) cn else ""
    }
    
    type_col <- col_of("doctype")
    lang_col <- col_of("language")
    ctry_col <- col_of("country")
    
    lang_from_text <- FALSE
    lang_values <- if (nzchar(lang_col)) {
      # Papers whose file gave no language get the one detected from the text.
      lv <- as.character(raw[[lang_col]])
      detected <- ifelse(v$doc_language %in% c("", "und"), NA_character_, v$doc_language)
      ifelse(is.na(lv) | !nzchar(lv), detected, lv)
    } else if (any(nzchar(v$doc_language))) {
      lang_from_text <- TRUE
      ifelse(v$doc_language == "", NA_character_, v$doc_language)
    } else {
      rep(NA_character_, n)
    }
    
    type_tab <- tally_categories(if (nzchar(type_col)) raw[[type_col]] else rep(NA, n), n)
    ctry_tab <- tally_categories(if (nzchar(ctry_col)) raw[[ctry_col]] else rep(NA, n), n, multi = TRUE)
    lang_tab <- tally_categories(lang_values, n)
    db_tab <- tally_categories(raw$Database, n, multi = TRUE)
    
    type_tab$value <- ifelse(type_tab$value == "Not reported", type_tab$value, pretty_doc_type(type_tab$value))
    keep_c <- ctry_tab$value != "Not reported"
    ctry_tab$value[keep_c] <- pretty_country(ctry_tab$value[keep_c])
    keep_l <- lang_tab$value != "Not reported"
    lang_tab$value[keep_l] <- pretty_language(lang_tab$value[keep_l])
    
    list(
      n = n,
      database = db_tab, type = type_tab, country = ctry_tab, language = lang_tab,
      cols = list(type = type_col, country = ctry_col, language = lang_col),
      lang_from_text = lang_from_text
    )
  })
  
  output$corpus_summary <- renderUI({
    r <- res()
    
    if (is.null(r)) {
      return(hint("Build a topic map first; the description of the corpus appears here."))
    }
    
    ct <- corpus_tables()
    yrs <- r$viz_df$doc_year[!is.na(r$viz_df$doc_year)]
    
    src <- function(col, what) {
      if (nzchar(col)) paste0(what, ": column '", col, "'") else paste0(what, ": no column found")
    }
    
    lang_src <- if (ct$lang_from_text) {
      "Language: detected from the titles and abstracts (cld3)"
    } else {
      src(ct$cols$language, "Language")
    }
    
    tagList(
      tags$p(
        class = "mb-1",
        sprintf("%s papers", format(ct$n, big.mark = ",")),
        if (length(yrs) > 0L) sprintf(", published %d–%d.", min(yrs), max(yrs)) else "."
      ),
      hint(
        "Percentages are shares of all papers in the corpus. A paper found in several databases, or with several countries, ",
        "counts once in each, so those percentages can add up to more than 100%. ",
        paste(
          c(src(ct$cols$type, "Document type"), src(ct$cols$country, "Country"), lang_src),
          collapse = " · "
        ), "."
      )
    )
  })
  
  corpus_dt <- function(key, label) {
    DT::renderDT({
      ct <- corpus_tables()
      d <- ct[[key]]
      
      df <- data.frame(
        d$value, d$papers, d$pct,
        check.names = FALSE, stringsAsFactors = FALSE
      )
      names(df) <- c(label, "Papers", "% of papers")
      
      DT::datatable(
        df,
        rownames = FALSE,
        selection = "none",
        options = list(pageLength = 10, dom = "ftip", scrollX = TRUE)
      ) %>%
        DT::formatStyle(
          "% of papers",
          background = DT::styleColorBar(c(0, 100), "#cfe3f7"),
          backgroundSize = "100% 70%",
          backgroundRepeat = "no-repeat",
          backgroundPosition = "center"
        )
    })
  }
  
  output$corpus_database <- corpus_dt("database", "Database")
  output$corpus_type <- corpus_dt("type", "Type")
  output$corpus_country <- corpus_dt("country", "Country")
  output$corpus_language <- corpus_dt("language", "Language")
  
  output$dl_corpus <- downloadHandler(
    filename = function() "corpus_description.csv",
    content = function(file) {
      ct <- corpus_tables()
      
      out <- bind_rows(
        ct$database %>% mutate(variable = "Database"),
        ct$type %>% mutate(variable = "Document type"),
        ct$country %>% mutate(variable = "Country"),
        ct$language %>% mutate(variable = "Language")
      ) %>%
        select(variable, category = value, papers, pct_of_papers = pct)
      
      readr::write_csv(out, file)
    }
  )
  
  # ---- Topics over time (100% stacked area) -------------------------------------------------
  
  year_bounds <- reactive({
    r <- req(res())
    yrs <- r$viz_df$doc_year
    yrs <- yrs[!is.na(yrs)]
    req(length(yrs) > 0L)
    c(min(yrs), max(yrs))
  })
  
  output$ts_controls <- renderUI({
    r <- res()
    
    if (is.null(r)) {
      return(hint("Build a topic map first; the controls appear here."))
    }
    
    if (all(is.na(r$viz_df$doc_year))) {
      return(hint("Your files have no publication years, so this chart is not available."))
    }
    
    yb <- year_bounds()
    
    tagList(
      sliderInput(
        "ts_n", "Number of topics (the most prevalent)",
        min = 1, max = max(1L, min(30L, r$n_topics)),
        value = min(15L, r$n_topics), step = 1, width = "100%"
      ),
      sliderInput(
        "ts_years", "Years",
        min = yb[1], max = yb[2],
        value = c(max(yb[1], yb[2] - 19L), yb[2]),
        step = 1, sep = "", width = "100%"
      ),
      bslib::input_switch("ts_unc", "Include Unclustered papers", value = FALSE),
      bslib::input_switch("ts_other", "Group the remaining topics as 'Other topics'", value = FALSE),
      hint("Shares are percentages of the papers shown in the chart."),
      downloadButton("dl_ts_png", "Download chart (PNG)", class = "btn-sm btn-outline-primary")
    )
  })
  
  ts_plot_obj <- reactive({
    r <- req(res())
    req(input$ts_n, input$ts_years)
    
    validate(need(input$ts_years[2] > input$ts_years[1], "Choose at least two years."))
    
    partial <- detect_partial_year(r$viz_df)
    if (!is.na(partial) && partial > input$ts_years[2]) partial <- NA_integer_
    
    shown <- r$viz_df %>% filter(!is.na(doc_year), doc_year <= input$ts_years[2])
    
    tt <- prepare_topic_time(
      shown,
      top_n = as.integer(input$ts_n),
      bin_years = 1L,
      partial_year = partial,
      year_from = input$ts_years[1],
      rank_basis = "window",
      include_unclustered = isTRUE(input$ts_unc),
      show_other = isTRUE(input$ts_other)
    )
    
    validate(need(tt$n_top > 0L, "No topics have papers in these years."))
    
    plot_topic_area_share(tt)
  })
  
  output$ts_plot <- renderPlot({
    ts_plot_obj()
  }, res = 110)
  
  output$dl_ts_png <- downloadHandler(
    filename = function() "topics_over_time.png",
    content = function(file) {
      ggplot2::ggsave(file, ts_plot_obj(), width = 11, height = 6.5, dpi = 300, bg = "white")
    }
  )
  
  # ---- Publication growth (line chart) -----------------------------------------------------------
  
  topic_choice_labels <- reactive({
    r <- req(res())
    s <- r$topic_summary
    
    stats::setNames(
      s$topic_key,
      paste0(s$topic_key, " \u00b7 ", stringr::str_trunc(s$topic_label_full, 55), " (n=", s$n_documents, ")")
    )
  })
  
  output$pg_controls <- renderUI({
    r <- res()
    
    if (is.null(r)) {
      return(hint("Build a topic map first; the controls appear here."))
    }
    
    if (all(is.na(r$viz_df$doc_year))) {
      return(hint("Your files have no publication years, so this chart is not available."))
    }
    
    yb <- year_bounds()
    choices <- topic_choice_labels()
    
    tagList(
      radioButtons(
        "pg_measure", "Show",
        choices = c(
          "Papers per year" = "count",
          "Share of each year's papers (%)" = "percent",
          "Cumulative papers" = "cumulative"
        ),
        selected = "count"
      ),
      selectizeInput(
        "pg_topics", "Topics to compare",
        choices = choices,
        selected = utils::head(unname(choices), 3L),
        multiple = TRUE, width = "100%",
        options = list(plugins = list("remove_button"), placeholder = "Pick one or more topics")
      ),
      bslib::input_switch("pg_total", "Show all papers", value = TRUE),
      bslib::input_switch("pg_smooth", "Smooth (3-year moving average)", value = FALSE),
      sliderInput(
        "pg_years", "Years",
        min = yb[1], max = yb[2], value = yb, step = 1, sep = "", width = "100%"
      ),
      downloadButton("dl_pg_png", "Download chart (PNG)", class = "btn-sm btn-outline-primary")
    )
  })
  
  pg_data <- reactive({
    r <- req(res())
    req(input$pg_measure, input$pg_years)
    
    measure <- input$pg_measure
    v <- r$viz_df %>% filter(!is.na(doc_year))
    all_years <- seq(min(v$doc_year), max(v$doc_year))
    
    make_series <- function(d, label) {
      tibble(doc_year = all_years) %>%
        left_join(count(d, doc_year, name = "n"), by = "doc_year") %>%
        mutate(n = ifelse(is.na(n), 0L, n), series = label)
    }
    
    totals <- make_series(v, "All papers")
    
    key_label <- stats::setNames(
      paste0(
        r$topic_summary$topic_key, " \u00b7 ",
        stringr::str_trunc(r$topic_summary$topic_label_full, 45)
      ),
      r$topic_summary$topic_key
    )
    
    selected <- as.character(input$pg_topics)
    
    pieces <- lapply(selected, function(k) {
      make_series(v %>% filter(topic_key == k), key_label[[k]])
    })
    
    series_list <- c(
      if (isTRUE(input$pg_total) && measure != "percent") list(totals),
      pieces
    )
    
    validate(need(length(series_list) > 0L, "Pick at least one topic or show all papers."))
    
    moving_avg <- function(x) {
      y <- as.numeric(stats::filter(x, rep(1 / 3, 3L), sides = 2))
      y[is.na(y)] <- x[is.na(y)]
      y
    }
    
    smooth <- isTRUE(input$pg_smooth) && measure != "cumulative"
    
    d <- bind_rows(series_list) %>%
      left_join(totals %>% select(doc_year, year_total = n), by = "doc_year") %>%
      group_by(series) %>%
      arrange(doc_year, .by_group = TRUE) %>%
      mutate(
        n_s = if (smooth) moving_avg(n) else as.numeric(n),
        total_s = if (smooth) moving_avg(year_total) else as.numeric(year_total),
        value = switch(
          measure,
          count = n_s,
          percent = ifelse(total_s > 0, 100 * n_s / total_s, NA_real_),
          cumulative = cumsum(n)
        )
      ) %>%
      ungroup() %>%
      filter(doc_year >= input$pg_years[1], doc_year <= input$pg_years[2])
    
    d$series <- factor(d$series, levels = unique(c(
      if (isTRUE(input$pg_total) && measure != "percent") "All papers",
      unname(key_label[selected])
    )))
    
    d
  })
  
  # Colours and axis title shared by the interactive chart and the PNG download
  pg_style <- reactive({
    d <- pg_data()
    series_names <- levels(d$series)
    topic_names <- setdiff(series_names, "All papers")
    
    list(
      palette = c(
        if ("All papers" %in% series_names) c("All papers" = "#4D4D4D"),
        stats::setNames(make_topic_palette(length(topic_names)), topic_names)
      ),
      y_title = switch(
        input$pg_measure,
        count = "Papers per year",
        percent = "Share of the year's papers (%)",
        cumulative = "Cumulative papers"
      )
    )
  })
  
  output$pg_plot <- plotly::renderPlotly({
    d <- pg_data()
    st <- pg_style()
    hover_fmt <- if (input$pg_measure == "percent") ".1f" else ",.1f"
    
    plotly::plot_ly(
      d,
      x = ~doc_year, y = ~value, color = ~series, colors = st$palette,
      type = "scatter", mode = "lines+markers",
      line = list(width = 2.2), marker = list(size = 5),
      hovertemplate = paste0("%{x}: %{y:", hover_fmt, "}<extra>%{fullData.name}</extra>")
    ) %>%
      plotly::layout(
        xaxis = list(title = "", dtick = 5),
        yaxis = list(title = st$y_title, rangemode = "tozero"),
        legend = list(orientation = "h", y = -0.15),
        hovermode = "x unified",
        margin = list(t = 10)
      ) %>%
      plotly::config(
        displaylogo = FALSE,
        toImageButtonOptions = list(
          format = "png", filename = "publication_growth", scale = 3
        )
      )
  })
  
  pg_plot_gg <- reactive({
    d <- pg_data()
    st <- pg_style()
    r <- req(res())
    
    partial <- detect_partial_year(r$viz_df)
    note <- if (!is.na(partial) && !is.null(input$pg_years) && input$pg_years[2] >= partial) {
      sprintf("%d is not a complete year, so its last point is lower than it will be.", partial)
    } else {
      NULL
    }
    
    ggplot2::ggplot(d, ggplot2::aes(x = doc_year, y = value, colour = series, group = series)) +
      ggplot2::geom_line(linewidth = 0.9) +
      ggplot2::geom_point(size = 1.8) +
      ggplot2::scale_colour_manual(values = st$palette, name = NULL) +
      ggplot2::scale_x_continuous(breaks = scales::breaks_width(5)) +
      ggplot2::scale_y_continuous(
        labels = if (input$pg_measure == "percent") {
          function(x) paste0(x, "%")
        } else {
          scales::comma
        },
        limits = c(0, NA),
        expand = ggplot2::expansion(mult = c(0, 0.05))
      ) +
      ggplot2::labs(x = NULL, y = st$y_title, caption = note) +
      ggplot2::theme_minimal(base_size = 12) +
      ggplot2::theme(
        legend.position = "bottom",
        panel.grid.minor = ggplot2::element_blank(),
        plot.caption = ggplot2::element_text(hjust = 0, colour = "grey35")
      ) +
      ggplot2::guides(colour = ggplot2::guide_legend(ncol = 2))
  })
  
  output$dl_pg_png <- downloadHandler(
    filename = function() "publication_growth.png",
    content = function(file) {
      ggplot2::ggsave(file, pg_plot_gg(), width = 11, height = 6.5, dpi = 300, bg = "white")
    }
  )
  
  output$pg_note <- renderUI({
    r <- req(res())
    partial <- detect_partial_year(r$viz_df)
    
    if (!is.na(partial) && !is.null(input$pg_years) && input$pg_years[2] >= partial) {
      hint(sprintf("%d is not a complete year, so its last point is lower than it will be.", partial))
    }
  })
  
  output$pg_words <- DT::renderDT({
    r <- req(res())
    selected <- as.character(input$pg_topics)
    req(length(selected) > 0L)
    
    med <- r$viz_df %>%
      group_by(topic_key) %>%
      summarise(median_year = stats::median(doc_year, na.rm = TRUE), .groups = "drop")
    
    df <- r$topic_summary %>%
      filter(topic_key %in% selected) %>%
      left_join(med, by = "topic_key") %>%
      transmute(
        Topic = topic_key,
        Label = topic_label_full,
        Papers = n_documents,
        `Median year` = median_year,
        `Words describing the topic` = vapply(
          strsplit(as.character(top_terms), " \\| "),
          function(x) paste(utils::head(x, 10L), collapse = ", "),
          character(1)
        )
      )
    
    DT::datatable(
      df,
      rownames = FALSE, selection = "none",
      options = list(dom = "t", paging = FALSE, scrollX = TRUE)
    )
  })
  
  # ---- Downloads -------------------------------------------------------------------------------------------
  
  output$dl_map <- downloadHandler(
    filename = function() {
      if (can_self_contain()) "topic_map.html" else "topic_map.zip"
    },
    content = function(file) {
      info <- req(map_info())
      
      if (can_self_contain()) {
        htmlwidgets::saveWidget(
          info$widget,
          file = file,
          selfcontained = TRUE,
          title = (res()$cfg$map_title %||% "Literature Topic Map")
        )
      } else {
        zip_directory(info$dir, file)
      }
    }
  )
  
  output$dl_papers <- downloadHandler(
    filename = function() "papers_with_topics.csv",
    content = function(file) readr::write_csv(req(res())$viz_df, file)
  )
  
  output$dl_topics <- downloadHandler(
    filename = function() "topic_summary.csv",
    content = function(file) readr::write_csv(req(res())$topic_summary, file)
  )
  
  output$dl_terms <- downloadHandler(
    filename = function() "topic_terms.csv",
    content = function(file) readr::write_csv(req(res())$topic_terms_df, file)
  )
  
  output$dl_settings <- downloadHandler(
    filename = function() "settings_used.csv",
    content = function(file) {
      r <- req(res())
      
      extra <- tibble::tibble(
        parameter = c(
          "result.n_papers", "result.n_topics", "result.n_unclustered",
          "result.embeddings_from_cache", "result.stopword_languages",
          "result.elapsed", "columns.used"
        ),
        value = c(
          r$n_docs, r$n_topics, r$n_unclustered,
          r$embeddings_cached,
          paste(r$stopword_languages, collapse = ", "),
          r$elapsed,
          paste(names(r$colmap), unlist(r$colmap), sep = "=", collapse = "; ")
        )
      )
      
      readr::write_csv(bind_rows(flatten_cfg(r$cfg), extra), file)
    }
  )
}

shinyApp(ui = ui, server = server)
