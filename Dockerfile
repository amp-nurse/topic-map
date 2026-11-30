# Literature Topic Map: the R/Shiny app with the real BERTopic library (Python),
# packaged so it runs the same everywhere: GitHub Codespaces, the Digital
# Research Alliance cloud, Google Cloud Run, or any computer with Docker.
#
# GitHub builds this automatically (see .github/workflows/build-image.yml).
# To build it yourself:  docker build -t topic-map .
#                        docker run -p 8080:8080 topic-map   -> http://localhost:8080

FROM rocker/r-ver:4.4.2

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CHW_TOPIC_VENV=/opt/venv \
    HF_HOME=/opt/hf \
    PORT=8080

# System libraries: Python, a compiler (hdbscan), pandoc (map download),
# protobuf (cld3 language detection), git and curl (needed by Codespaces)
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-dev build-essential pandoc \
      libcurl4-openssl-dev libssl-dev libxml2-dev zlib1g-dev \
            libprotobuf-dev protobuf-compiler git curl ca-certificates \
      libuv1-dev libicu-dev \
    && rm -rf /var/lib/apt/lists/*

# Python: BERTopic and friends (CPU-only PyTorch keeps the image much smaller)
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && /opt/venv/bin/pip install --no-cache-dir \
         sentence-transformers bertopic hdbscan umap-learn scikit-learn

# R packages: current versions (bertopicr was published in 2026, after this
# R version's frozen package snapshot), as pre-built binaries from Posit
RUN . /etc/os-release \
    && install2.r --error --skipinstalled \
         -r "https://packagemanager.posit.co/cran/__linux__/${VERSION_CODENAME}/latest" \
      shiny bslib DT dplyr tibble stringr stringi readr plotly htmlwidgets \
      rmarkdown scales jsonlite stopwords reticulate bertopicr tidyr ggplot2 \
      cld3 countrycode readxl zip

# Download the default language model now, so users do not wait for it.
RUN /opt/venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && chmod -R a+rwX /opt/hf

# Check that every R package loads and R can see every Python module
RUN Rscript -e 'pkgs <- c("shiny", "bslib", "DT", "dplyr", "tibble", "stringr", "stringi", "readr", "plotly", "htmlwidgets", "rmarkdown", "scales", "jsonlite", "stopwords", "reticulate", "bertopicr", "tidyr", "ggplot2", "cld3", "countrycode", "readxl", "zip", "fs", "sass"); \
    for (p in pkgs) suppressPackageStartupMessages(library(p, character.only = TRUE)); \
    reticulate::use_virtualenv("/opt/venv", required = TRUE); \
    for (m in c("sentence_transformers", "bertopic", "hdbscan", "umap", "sklearn")) \
      if (!reticulate::py_module_available(m)) stop("Missing Python module: ", m); \
    cat("All R packages and Python modules load\n")'

WORKDIR /app
COPY app.R /app/app.R

EXPOSE 8080
CMD ["R", "--quiet", "-e", "shiny::runApp('/app', host = '0.0.0.0', port = as.integer(Sys.getenv('PORT', '8080')), launch.browser = FALSE)"]
