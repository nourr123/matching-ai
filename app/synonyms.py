"""Petit lexique français / darija utilisé UNIQUEMENT par le mode de secours (sans LLM).

Les clés sont les catégories de providers.json (comparées après normalisation).
Les termes sont écrits sans accents ; une expression de plusieurs mots compte double.
Ce lexique est volontairement limité : il ne prétend pas couvrir toute la darija.
"""

from __future__ import annotations

FALLBACK_LEXICON: dict[str, list[str]] = {
    "Plomberie": [
        "plombier", "plomberie", "eau", "sabbek", "sabek", "sbabki", "fuite", "fuit", "robinet", "robini",
        "evier", "lavabo", "wc", "toilette", "chasse", "canalisation", "tuyau", "tiyou", "bouche",
        "debouchage", "sanitaire", "douche", "baignoire", "inondation", "inonde", "ysayel", "sayel",
        "chauffe eau", "degat des eaux", "eau partout", "fuite d eau", "l eau coule",
    ],
    "Électricité": [
        "electricien", "electricite", "electrique", "trisien", "trisian", "tricien", "elektricien",
        "courant", "coupure", "disjoncteur", "prise", "priz", "lampe", "lumiere", "eclairage",
        "ampoule", "dhaw", "dhaou", "daw", "kahraba", "kahrba", "interrupteur", "compteur", "steg",
        "cable", "court circuit", "coupure de courant", "panne de courant", "plus de courant",
    ],
    "Climatisation": [
        "climatiseur", "climatisation", "clim", "klim", "klima", "klimatizeur", "klimatiseur",
        "climatizeur", "split", "refroidit", "refroidir", "chauffage", "yberred", "berd", "skhana",
        "sxana", "chauffage central", "air conditionne",
    ],
    "Menuiserie": [
        "menuisier", "menuiserie", "nejjar", "najjar", "nejar", "bois", "placard", "armoire",
        "dressing", "fenetre", "volet", "aluminium", "alu", "baie vitree", "porte en bois",
        "cuisine sur mesure",
    ],
    "Peinture": [
        "peintre", "peinture", "peindre", "dahhen", "dahen", "dhen", "sbigha", "enduit", "facade",
        "etancheite", "repeindre", "murs",
    ],
    "Ménage": [
        "menage", "nettoyage", "nettoyer", "nadhafa", "ndhafa", "tandhif", "khaddema", "khadema",
        "aspirateur", "vitres", "tapis", "zarbiya", "femme de menage", "faire le menage",
    ],
    "Cours particuliers": [
        "cours", "professeur", "prof", "enseignant", "maths", "math", "mathematiques", "physique",
        "anglais", "francais", "bac", "college", "lycee", "examen", "9raya", "qraya", "dars", "drous",
        "etude", "revision", "cours particulier",
    ],
    "Mécanique auto": [
        "mecanicien", "mecanique", "garage", "voiture", "auto", "karhba", "karhab", "vidange",
        "frein", "freins", "batterie", "pneu", "pneus", "moteur", "mekanisyen", "diagnostic",
        "embrayage", "crevaison",
    ],
    "Photographie": [
        "photographe", "photo", "photos", "shooting", "tsawer", "taswira", "fiancailles", "khotba",
        "video", "reportage photo",
    ],
    "Coiffure à domicile": [
        "coiffeuse", "coiffeur", "coiffure", "brushing", "cheveux", "ch3ar", "maquillage",
        "makeup", "machta", "mariee", "coupe de cheveux",
    ],
    "Jardinage": [
        "jardinier", "jardin", "jardinage", "haie", "haies", "gazon", "pelouse", "arrosage",
        "arbre", "arbres", "plantes", "jnina", "jneyna", "taille de haie",
    ],
    "Serrurerie": [
        "serrurier", "serrure", "cle", "cles", "clef", "clefs", "mfteh", "mafte7", "mefte7",
        "cadenas", "verrou", "cylindre", "bloque dehors", "porte claquee", "perdu mes cles",
        "ouvrir la porte", "porte bloquee",
    ],
    "Déménagement": [
        "demenagement", "demenager", "demenageur", "camion", "cartons", "n7awel", "nhawel",
        "transport de meubles", "n7awel dar", "changer de maison",
    ],
    "Garde d’enfants": [
        "babysitter", "baby sitter", "nounou", "garde d enfants", "sghar", "bebe", "enfants",
        "tfol", "aide aux devoirs", "garder mes enfants",
    ],
    "Informatique": [
        "ordinateur", "ordi", "pc", "laptop", "telephone", "tilifoun", "wifi", "internet",
        "reseau", "ecran", "virus", "windows", "routeur", "modem", "connexion",
    ],
    "Électroménager": [
        "electromenager", "frigo", "refrigerateur", "frigidaire", "frijider", "four", "congelateur",
        "lave linge", "machine a laver", "lave vaisselle", "micro ondes", "machina",
    ],
}

# Indices de demandes hors catalogue : s'ils apparaissent et que le lexique ne trouve
# qu'un indice faible, le mode secours préfère répondre « aucun prestataire ».
OUT_OF_CATALOG_HINTS: frozenset[str] = frozenset(
    """
    veterinaire veto chat chien chiens chats animal animaux medecin docteur dentiste pharmacie
    pharmacien infirmier infirmiere avocat notaire comptable taxi chauffeur cuisinier traiteur
    restaurant pizza hotel banque assurance psychologue kine kinesitherapeute tbib
    """.split()
)
