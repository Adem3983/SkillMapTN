"""
skills_extractor.py - extraction de competences par taxonomie (nom canonique + alias FR/EN).

Principe (cahier des charges, section 10) : on ne DEVINE rien. Une competence n'est retournee
que si l'un de ses alias apparait dans le texte. Les doublons d'alias (Python / PYTHON programming,
sklearn / scikit-learn, ML / machine learning...) sont fusionnes sous un seul nom canonique.

Convention d'alias :
  "=ML"  -> correspondance SENSIBLE A LA CASSE (sigles ambigus : ML, DL, AI, SAP, Go...)
  sinon  -> insensible a la casse
Ajouter une competence = ajouter une ligne dans TAXONOMY. Pas besoin de toucher au reste.
"""
import re
import unicodedata

# canonique : (categorie, [alias...])
TAXONOMY = {
    # --- Langages ---
    "Python": ("Langage", ["python", "python programming", "programmation python"]),
    "R": ("Langage", ["langage R", "R programming", "RStudio", "R Studio", "=R/Python", "=Python/R"]),
    "SQL": ("Langage", ["sql", "t-sql", "pl/sql", "plsql", "requêtes sql", "requetes sql"]),
    "Java": ("Langage", ["java", "java ee", "j2ee"]),
    "JavaScript": ("Langage", ["javascript", "js es6", "=JS", "ecmascript"]),
    "TypeScript": ("Langage", ["typescript"]),
    "C/C++": ("Langage", ["c++", "langage C", "langage c/c++", "=C/C++", "embedded c"]),
    "C#": ("Langage", ["c#", "c sharp"]),
    "PHP": ("Langage", ["php"]),
    "Scala": ("Langage", ["scala"]),
    "Go": ("Langage", ["golang", "=Go"]),
    "Kotlin": ("Langage", ["kotlin"]),
    "Swift": ("Langage", ["=Swift", "swiftui"]),
    "Dart": ("Langage", ["dart"]),
    "Bash/Shell": ("Langage", ["bash", "shell scripting", "scripting shell", "powershell"]),
    # --- Data / analyse ---
    "pandas": ("Data", ["pandas"]),
    "NumPy": ("Data", ["numpy"]),
    "Matplotlib": ("Data", ["matplotlib"]),
    "Seaborn": ("Data", ["seaborn"]),
    "Plotly": ("Data", ["plotly"]),
    "Excel": ("Data", ["excel", "microsoft excel", "vba"]),
    "Statistics": ("Data", ["statistiques", "statistics", "statistical analysis", "analyse statistique",
                            "tests statistiques", "statistical"]),
    "Data Visualization": ("Data", ["data visualization", "data visualisation", "visualisation de données",
                                    "visualisation des données", "dataviz", "data viz"]),
    "Data Analysis": ("Data", ["data analysis", "analyse de données", "analyse des données", "data analytics"]),
    "Data Cleaning": ("Data", ["data cleaning", "nettoyage de données", "nettoyage des données",
                               "data preprocessing", "prétraitement des données", "data wrangling"]),
    "Feature Engineering": ("Data", ["feature engineering"]),
    "Time Series": ("Data", ["time series", "séries temporelles", "series temporelles", "séries chronologiques"]),
    # --- ML / IA ---
    "Machine Learning": ("ML/IA", ["machine learning", "=ML", "apprentissage automatique",
                                   "apprentissage machine", "modèles prédictifs", "modeles predictifs",
                                   "predictive modeling", "predictive models"]),
    "Deep Learning": ("ML/IA", ["deep learning", "=DL", "apprentissage profond", "réseaux de neurones",
                                "reseaux de neurones", "neural networks", "cnn", "lstm"]),
    "scikit-learn": ("ML/IA", ["scikit-learn", "scikit learn", "sklearn"]),
    "TensorFlow": ("ML/IA", ["tensorflow"]),
    "Keras": ("ML/IA", ["keras"]),
    "PyTorch": ("ML/IA", ["pytorch"]),
    "XGBoost": ("ML/IA", ["xgboost", "lightgbm", "gradient boosting"]),
    "NLP": ("ML/IA", ["nlp", "traitement du langage naturel", "natural language processing"]),
    "Computer Vision": ("ML/IA", ["computer vision", "vision par ordinateur", "vision artificielle",
                                  "opencv", "traitement d'images", "traitement d’images", "image processing", "yolo"]),
    "LLM": ("ML/IA", ["llm", "llms", "large language model", "grands modèles de langage", "gpt", "chatgpt",
                      "openai", "gemini", "mistral", "llama", "ollama"]),
    "Generative AI": ("ML/IA", ["generative ai", "genai", "ia générative", "ia generative",
                                "intelligence artificielle générative"]),
    "RAG": ("ML/IA", ["rag", "retrieval-augmented generation", "retrieval augmented generation"]),
    "LangChain": ("ML/IA", ["langchain", "langgraph", "llamaindex", "crewai"]),
    "Prompt Engineering": ("ML/IA", ["prompt engineering", "prompt design", "ingénierie des prompts"]),
    "Hugging Face": ("ML/IA", ["hugging face", "huggingface", "transformers"]),
    "AI Agents": ("ML/IA", ["agents ia", "agents intelligents", "ai agents", "agentic", "agentique", "multi-agent"]),
    "MLOps": ("ML/IA", ["mlops", "mlflow", "kubeflow", "model serving"]),
    "Artificial Intelligence": ("ML/IA", ["intelligence artificielle", "artificial intelligence", "=AI", "=IA"]),
    "Reinforcement Learning": ("ML/IA", ["reinforcement learning", "apprentissage par renforcement"]),
    # --- Bases de données ---
    "PostgreSQL": ("Base de données", ["postgresql", "postgres"]),
    "MySQL": ("Base de données", ["mysql", "mariadb"]),
    "SQL Server": ("Base de données", ["sql server", "mssql", "ssms"]),
    "Oracle": ("Base de données", ["oracle"]),
    "MongoDB": ("Base de données", ["mongodb", "nosql"]),
    "Redis": ("Base de données", ["redis"]),
    "Elasticsearch": ("Base de données", ["elasticsearch", "elk", "kibana", "logstash"]),
    "SQLite": ("Base de données", ["sqlite"]),
    "Neo4j": ("Base de données", ["neo4j", "graph database", "base de données graphe"]),
    "Vector Database": ("Base de données", ["vector database", "base de données vectorielle", "bases vectorielles",
                                             "faiss", "chroma", "pinecone", "qdrant", "milvus"]),
    # --- BI ---
    "Power BI": ("BI", ["power bi", "powerbi", "power-bi", "dax"]),
    "Tableau": ("BI", ["tableau software", "tableau desktop", "tableau public"]),
    "Qlik": ("BI", ["qlik", "qlikview", "qlik sense"]),
    "Business Intelligence": ("BI", ["business intelligence", "informatique décisionnelle", "décisionnel", "BI developer", "BI analyst"]),
    "Data Warehouse": ("BI", ["data warehouse", "entrepôt de données", "entrepots de donnees", "datawarehouse",
                              "data mart", "olap", "modélisation dimensionnelle"]),
    "KPI & Reporting": ("BI", ["kpi", "reporting", "tableaux de bord", "tableau de bord", "dashboard", "dashboards"]),
    # --- Data engineering ---
    "ETL": ("Data Engineering", ["etl", "elt", "talend", "ssis", "informatica", "pentaho"]),
    "Apache Spark": ("Data Engineering", ["spark", "pyspark"]),
    "Hadoop": ("Data Engineering", ["hadoop", "hive", "hdfs"]),
    "Kafka": ("Data Engineering", ["kafka", "rabbitmq"]),
    "Airflow": ("Data Engineering", ["airflow"]),
    "dbt": ("Data Engineering", ["=dbt"]),
    "Databricks": ("Data Engineering", ["databricks", "snowflake", "bigquery", "redshift"]),
    "Big Data": ("Data Engineering", ["big data", "bigdata", "données massives"]),
    "Data Pipeline": ("Data Engineering", ["data pipeline", "data pipelines", "pipelines de données",
                                           "pipeline de données", "pipelines de donnees"]),
    # --- Web / dev ---
    "React": ("Web", ["react", "reactjs", "react.js", "next.js", "nextjs"]),
    "Angular": ("Web", ["angular", "angularjs"]),
    "Vue.js": ("Web", ["vue.js", "vuejs", "nuxt"]),
    "Node.js": ("Web", ["node.js", "nodejs", "express.js", "expressjs", "nestjs"]),
    "Django": ("Web", ["django"]),
    "Flask": ("Web", ["flask"]),
    "FastAPI": ("Web", ["fastapi"]),
    "Spring Boot": ("Web", ["spring boot", "springboot", "spring framework"]),
    "Laravel": ("Web", ["laravel", "symfony"]),
    ".NET": ("Web", [".net", "asp.net", "dotnet"]),
    "HTML/CSS": ("Web", ["html", "html5", "css", "css3", "tailwind", "bootstrap"]),
    "REST API": ("Web", ["rest api", "restful", "api rest", "apis rest", "api restful", "graphql", "microservices",
                         "microservice", "=API", "=APIs"]),
    "Odoo": ("Web", ["odoo"]),
    "Flutter": ("Mobile", ["flutter", "react native"]),
    "Android": ("Mobile", ["android", "android studio"]),
    "iOS": ("Mobile", ["=iOS"]),
    "Streamlit": ("Web", ["streamlit", "gradio"]),
    # --- DevOps / Cloud ---
    "Git": ("DevOps", ["=Git", "github", "gitlab", "bitbucket"]),
    "Docker": ("DevOps", ["docker", "conteneurisation", "containerization"]),
    "Kubernetes": ("DevOps", ["kubernetes", "=K8s", "k8s", "helm"]),
    "CI/CD": ("DevOps", ["ci/cd", "ci-cd", "jenkins", "github actions", "gitlab ci", "intégration continue",
                         "continuous integration"]),
    "DevOps": ("DevOps", ["devops", "devsecops"]),
    "Terraform": ("DevOps", ["terraform", "ansible", "infrastructure as code", "=IaC"]),
    "Linux": ("DevOps", ["linux", "unix", "ubuntu", "debian", "centos"]),
    "AWS": ("Cloud", ["aws", "amazon web services", "ec2", "s3 bucket"]),
    "Azure": ("Cloud", ["azure", "azure data factory"]),
    "GCP": ("Cloud", ["gcp", "google cloud"]),
    "Cloud Computing": ("Cloud", ["cloud computing", "cloud", "openstack", "vmware", "virtualisation"]),
    "Monitoring": ("DevOps", ["prometheus", "grafana", "nagios", "zabbix", "monitoring", "supervision"]),
    # --- Réseaux / sécurité ---
    "Networking": ("Réseaux", ["réseaux informatiques", "reseaux informatiques", "tcp/ip", "cisco", "routage",
                               "switching", "vlan", "bgp", "ospf", "networking", "sd-wan", "5g"]),
    "Cybersecurity": ("Sécurité", ["cybersécurité", "cybersecurite", "cyber sécurité", "cybersecurity",
                                   "sécurité informatique", "securite informatique", "pentest",
                                   "penetration testing", "tests d'intrusion", "tests d’intrusion", "analyste soc", "soc analyst",
                                   "security operations center", "siem",
                                   "owasp", "firewall", "pare-feu", "fortinet", "fortigate", "iam", "pam",
                                   "forensic", "ids/ips"]),
    # --- Embarqué / IoT ---
    "Embedded Systems": ("Embarqué/IoT", ["embarqué", "embarque", "embarquée", "embarqués", "embarquées", "esp32",
                                          "microcontrôleurs", "microcontroleurs", "embedded", "firmware", "stm32", "arduino",
                                          "raspberry pi", "rtos", "freertos", "microcontrôleur", "microcontroleur",
                                          "fpga", "vhdl", "verilog"]),
    "IoT": ("Embarqué/IoT", ["iot", "iiot", "mqtt", "lora", "lorawan", "scada", "plc", "automate programmable"]),
    # --- ERP / gestion / méthodes ---
    "SAP": ("ERP", ["=SAP", "sap s/4hana", "s/4hana", "abap"]),
    "ERP": ("ERP", ["erp", "dynamics 365", "microsoft dynamics"]),
    "Agile/Scrum": ("Méthodes", ["agile", "scrum", "kanban", "jira"]),
    "Testing": ("Méthodes", ["tests unitaires", "unit testing", "pytest", "junit", "selenium", "cypress",
                             "tests automatisés", "test automation"]),
    "UML/Modeling": ("Méthodes", ["uml", "merise", "bpmn", "modélisation uml"]),
    "Figma/UX": ("Méthodes", ["figma", "ux/ui", "ui/ux", "wireframe", "maquettes"]),
    "RPA/Automation": ("Méthodes", ["rpa", "uipath", "power automate", "n8n", "zapier"]),
    "Simulation": ("Méthodes", ["matlab", "simulink", "simulation"]),
    "Finance/Actuariat": ("Domaine", ["actuariat", "actuarial", "solvency", "ifrs", "risque de crédit",
                                      "credit risk", "scoring"]),
}


def _norm(s: str) -> str:
    """Normalise apostrophes/espaces (les accents sont conserves : la taxonomie les contient)."""
    s = unicodedata.normalize("NFC", s)
    return s.replace("’", "'").replace("\u00a0", " ")


def _compile():
    rules = []  # (canonical, category, compiled_regex)
    for canon, (cat, aliases) in TAXONOMY.items():
        ci, cs = [], []
        for a in aliases:
            (cs if a.startswith("=") else ci).append(re.escape(_norm(a.lstrip("="))))
        # frontieres : pas de lettre/chiffre/+/#  avant ou apres
        # (".net" et "c++" commencent/finissent par un symbole : (?<![\w]) suffit)
        left, right = r"(?<![\w+#])", r"(?![\w+#])"
        # "." final (ex : "react.js ") ne doit pas empecher le match en fin de phrase
        if ci:
            rules.append((canon, cat, re.compile(left + "(?:" + "|".join(sorted(ci, key=len, reverse=True)) + ")" + right, re.I)))
        if cs:
            rules.append((canon, cat, re.compile(left + "(?:" + "|".join(sorted(cs, key=len, reverse=True)) + ")" + right)))
    return rules


_RULES = _compile()


def extract_skills(text: str, with_evidence: bool = False):
    """Retourne la liste des competences canoniques, dans l'ordre de 1ere apparition.
    with_evidence=True -> liste de dicts {skill, category, matched} (tracabilite / explicabilite)."""
    if not text:
        return []
    text = _norm(text)
    found = {}
    for canon, cat, rx in _RULES:
        m = rx.search(text)
        if m and (canon not in found or m.start() < found[canon][0]):
            found[canon] = (m.start(), cat, m.group(0))
    ordered = sorted(found.items(), key=lambda kv: kv[1][0])
    if with_evidence:
        return [{"skill": k, "category": v[1], "matched": v[2]} for k, v in ordered]
    return [k for k, _ in ordered]


def build_description(skills, title: str = "") -> str:
    """Phrase standardisee a partir des competences EXTRAITES (aucune competence ajoutee).
    Vide si aucune competence n'a ete trouvee : on ne fabrique pas de description."""
    if not skills:
        return ""
    role = f" for a {title.strip()} position" if title and title.strip() else ""
    if len(skills) == 1:
        lst = skills[0]
    else:
        lst = ", ".join(skills[:-1]) + " and " + skills[-1]
    return f"We are looking for a candidate{role} with experience in {lst}."


if __name__ == "__main__":
    import sys
    txt = " ".join(sys.argv[1:]) or "Python, pandas, ML, deep learning, Power BI"
    print(extract_skills(txt, with_evidence=True))
