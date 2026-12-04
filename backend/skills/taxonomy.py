from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class Relationship:
    source_id: str
    target_id: str
    kind: str


CATEGORIES = frozenset({
    "ai_ml",
    "software_development",
    "data_engineering",
    "general_engineering",
})

# Bare "c" and "r" are intentionally absent. extract.py accepts those
# tokens only inside a sentence that already names another language.
SKILLS: tuple[Skill, ...] = (
    Skill("machine-learning", "Machine Learning", "ai_ml", ("machine learning", "machine-learning", "ml")),
    Skill("deep-learning", "Deep Learning", "ai_ml", ("deep learning", "deep-learning")),
    Skill("scikit-learn", "scikit-learn", "ai_ml", ("scikit-learn", "scikit learn", "sklearn")),
    Skill("tensorflow", "TensorFlow", "ai_ml", ("tensorflow",)),
    Skill("pytorch", "PyTorch", "ai_ml", ("pytorch",)),
    Skill("nlp", "NLP", "ai_ml", ("nlp", "natural language processing")),
    Skill("computer-vision", "Computer Vision", "ai_ml", ("computer vision",)),
    Skill("pandas", "pandas", "ai_ml", ("pandas",)),
    Skill("numpy", "NumPy", "ai_ml", ("numpy",)),
    Skill("spacy", "spaCy", "ai_ml", ("spacy",)),
    Skill("python", "Python", "software_development", ("python", "python programming", "python3")),
    Skill("java", "Java", "software_development", ("java",)),
    Skill("javascript", "JavaScript", "software_development", ("javascript", "java script", "js")),
    Skill("typescript", "TypeScript", "software_development", ("typescript",)),
    Skill("c", "C", "software_development", ("c programming", "c language", "ansi c")),
    Skill("cpp", "C++", "software_development", ("c++", "cpp")),
    Skill("csharp", "C#", "software_development", ("c#", "csharp")),
    Skill("go", "Go", "software_development", ("golang", "go language", "go programming")),
    Skill("r", "R", "software_development", ("r programming", "r language")),
    Skill("objective-c", "Objective-C", "software_development", ("objective-c", "objective c")),
    Skill("nodejs", "Node.js", "software_development", ("node.js", "nodejs", "node js")),
    Skill("rest-api", "REST API", "software_development", ("rest api", "rest apis", "restful api", "restful apis")),
    Skill("api", "API", "software_development", ("api",)),
    Skill("git", "Git", "software_development", ("git",)),
    Skill("github", "GitHub", "software_development", ("github",)),
    Skill("docker", "Docker", "software_development", ("docker",)),
    Skill("cicd", "CI/CD", "software_development", ("ci/cd", "ci cd", "cicd")),
    Skill("react", "React", "software_development", ("react",)),
    Skill("django", "Django", "software_development", ("django",)),
    Skill("flask", "Flask", "software_development", ("flask",)),
    Skill("sql", "SQL", "data_engineering", ("sql",)),
    Skill("mysql", "MySQL", "data_engineering", ("mysql",)),
    Skill("postgresql", "PostgreSQL", "data_engineering", ("postgresql", "postgres")),
    Skill("sqlite", "SQLite", "data_engineering", ("sqlite",)),
    Skill("spark", "Spark", "data_engineering", ("spark", "apache spark")),
    Skill("pyspark", "PySpark", "data_engineering", ("pyspark",)),
    Skill("etl", "ETL", "data_engineering", ("etl",)),
    Skill("elt", "ELT", "data_engineering", ("elt",)),
    Skill("airflow", "Airflow", "data_engineering", ("airflow", "apache airflow")),
    Skill("dbt", "dbt", "data_engineering", ("dbt",)),
    Skill("hadoop", "Hadoop", "data_engineering", ("hadoop",)),
    Skill("kafka", "Kafka", "data_engineering", ("kafka", "apache kafka")),
    Skill("mongodb", "MongoDB", "data_engineering", ("mongodb", "mongo db")),
    Skill("kubernetes", "Kubernetes", "general_engineering", ("kubernetes", "k8s")),
    Skill("aws", "AWS", "general_engineering", ("aws", "amazon web services")),
    Skill("azure", "Azure", "general_engineering", ("azure",)),
    Skill("gcp", "GCP", "general_engineering", ("gcp", "google cloud")),
)

RELATIONSHIPS: tuple[Relationship, ...] = (
    Relationship("pyspark", "spark", "related"),
    Relationship("elt", "etl", "related"),
    Relationship("mysql", "sql", "related"),
    Relationship("postgresql", "sql", "related"),
    Relationship("sqlite", "sql", "related"),
    Relationship("nodejs", "javascript", "related"),
    Relationship("typescript", "javascript", "related"),
    Relationship("objective-c", "c", "related"),
    Relationship("cpp", "c", "related"),
    Relationship("csharp", "c", "related"),
    Relationship("rest-api", "api", "related"),
    Relationship("github", "git", "related"),
)

PROGRAMMING_LANGUAGE_IDS = frozenset({
    "python",
    "java",
    "javascript",
    "typescript",
    "c",
    "cpp",
    "csharp",
    "go",
    "r",
    "objective-c",
})


def build_indexes(
    skills: tuple[Skill, ...],
    relationships: tuple[Relationship, ...],
) -> tuple[dict[str, str], dict[str, Skill]]:
    alias_to_id: dict[str, str] = {}
    skill_by_id: dict[str, Skill] = {}
    for skill in skills:
        if skill.category not in CATEGORIES:
            raise ValueError(f"Unknown category for {skill.id}: {skill.category}")
        if skill.id in skill_by_id:
            raise ValueError(f"Duplicate skill id: {skill.id}")
        if not skill.aliases:
            raise ValueError(f"Skill has no aliases: {skill.id}")
        skill_by_id[skill.id] = skill
        for alias in skill.aliases:
            key = alias.casefold()
            if key in alias_to_id:
                raise ValueError(f"Duplicate alias: {alias}")
            alias_to_id[key] = skill.id
    for relationship in relationships:
        if relationship.kind != "related":
            raise ValueError(f"Unknown relationship kind: {relationship.kind}")
        if relationship.source_id not in skill_by_id:
            raise ValueError(f"Unknown relationship source: {relationship.source_id}")
        if relationship.target_id not in skill_by_id:
            raise ValueError(f"Unknown relationship target: {relationship.target_id}")
    return alias_to_id, skill_by_id


ALIAS_TO_ID, SKILL_BY_ID = build_indexes(SKILLS, RELATIONSHIPS)

_missing_languages = PROGRAMMING_LANGUAGE_IDS - set(SKILL_BY_ID)
if _missing_languages:
    raise ValueError(f"Unknown programming language ids: {sorted(_missing_languages)}")
