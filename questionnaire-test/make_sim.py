"""Generate 100 SIMULATED personas (18-34, Morocco) answering the
'Les créateurs de contenu sur Instagram au Maroc' questionnaire.

Every row is synthetic. Output is for pilot-testing the questionnaire and
building the analysis pipeline only -- never to be reported as real data.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2027)
N = 100
SIM = "SIMULÉ – pas un vrai répondant"

# ---------------------------------------------------------------- items
ITEMS = [
    # code, construct, exact question text from the form, scale anchors
    ("PSR1", "Relation parasociale", "J'attends avec impatience les nouvelles publications de cette personne", "1 = pas du tout d'accord … 7 = tout à fait d'accord"),
    ("PSR2", "Relation parasociale", "Quand je regarde son contenu, j'ai le sentiment de faire partie de son groupe", "1 = pas du tout d'accord … 7 = tout à fait d'accord"),
    ("PSR3", "Relation parasociale", "J'aimerais rencontrer cette personne dans la vraie vie.", "1 = pas du tout d'accord … 7 = tout à fait d'accord"),
    ("DISC1", "Divulgation du sponsoring", "Il/elle indique qu'il s'agit d'une publicité dans son contenu.", "1 = jamais … 7 = toujours"),
    ("DISC2", "Divulgation du sponsoring", "Il/elle indique que ce contenu est sponsorisé.", "1 = jamais … 7 = toujours"),
    ("DISC3", "Divulgation du sponsoring", "Les contenus réalisés avec une marque portent une mention signalant la publicité.", "1 = jamais … 7 = toujours"),
    ("CRED1", "Confiance envers le créateur", "J'ai le sentiment que cette personne est honnête.", "1 … 7 (pas de libellés dans le formulaire)"),
    ("CRED2", "Confiance envers le créateur", "Je considère cette personne comme digne de confiance", "1 … 7 (pas de libellés dans le formulaire)"),
    ("CRED3", "Confiance envers le créateur", "J'ai le sentiment que cette personne dit toujours la vérité.", "1 … 7 (pas de libellés dans le formulaire)"),
    ("BT1", "Confiance envers la marque", "J'ai confiance en cette marque.", "1 … 7 (pas de libellés dans le formulaire)"),
    ("BT2", "Confiance envers la marque", "Je peux compter sur cette marque.", "1 … 7 (pas de libellés dans le formulaire)"),
    ("BT3", "Confiance envers la marque", "Cette marque est une marque honnête.", "1 … 7 (pas de libellés dans le formulaire)"),
]

# ---------------------------------------------------------------- profiles
CITIES = ["Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir", "Meknès",
          "Oujda", "Kénitra", "Tétouan", "Salé", "El Jadida", "Béni Mellal", "Laâyoune"]
CITY_W = np.array([22, 13, 10, 9, 9, 7, 6, 5, 5, 4, 4, 3, 2, 1], float)
CATEGORIES = {
    "Mode": "Marque de vêtements",
    "Beauté / maquillage": "Marque de cosmétiques",
    "Lifestyle": "Marque de télécom",
    "Humour": "Marque de boissons",
    "Cuisine / food": "Marque agroalimentaire",
    "Sport / fitness": "Marque de sport",
    "Tech / gaming": "Marque d'électronique",
    "Voyage": "Marque de voyage / hôtel",
    "Famille / maternité": "Marque de produits bébé",
    "Business / entrepreneuriat": "Application / fintech",
}
INSTA_TIME = ["< 30 min/jour", "30 min – 1 h/jour", "1 – 2 h/jour", "2 – 3 h/jour", "> 3 h/jour"]

ages = np.clip(np.round(rng.gamma(4.0, 1.7, N) + 18), 18, 34).astype(int)
gender = rng.choice(["Femme", "Homme"], N, p=[0.53, 0.47])
city = rng.choice(CITIES, N, p=CITY_W / CITY_W.sum())


def occupation(age):
    if age <= 21:
        return rng.choice(["Étudiant(e)", "Étudiant(e) + job à temps partiel", "En recherche d'emploi"], p=[.75, .15, .10])
    if age <= 25:
        return rng.choice(["Étudiant(e)", "Salarié(e) secteur privé", "En recherche d'emploi", "Freelance", "Stagiaire"], p=[.40, .25, .15, .10, .10])
    return rng.choice(["Salarié(e) secteur privé", "Fonctionnaire", "Freelance", "Entrepreneur(e)", "En recherche d'emploi", "Au foyer"], p=[.40, .15, .15, .10, .12, .08])


def education(age, occ):
    if age <= 20:
        return rng.choice(["Baccalauréat", "Bac +1/+2"], p=[.5, .5])
    if "Étudiant" in occ:
        return rng.choice(["Bac +2/+3", "Bac +4/+5"], p=[.6, .4])
    return rng.choice(["Baccalauréat", "Bac +2/+3", "Bac +4/+5", "Doctorat"], p=[.2, .4, .35, .05])


occ = [occupation(a) for a in ages]
edu = [education(a, o) for a, o in zip(ages, occ)]
langs = rng.choice(["Darija, français", "Darija, arabe, français", "Darija, français, anglais",
                    "Darija, amazighe, français", "Darija, arabe, anglais"], N, p=[.30, .25, .25, .12, .08])
insta = [INSTA_TIME[min(4, max(0, int(round(rng.normal(2.3 - (a - 18) * 0.05, 1.0)))))] for a in ages]

cat_names = list(CATEGORIES)
cat = []
for g in gender:
    p = np.array([14, 16, 14, 12, 10, 9, 8, 7, 5, 5], float) if g == "Femme" else np.array([10, 2, 12, 20, 9, 16, 17, 7, 1, 6], float)
    cat.append(rng.choice(cat_names, p=p / p.sum()))

# ---------------------------------------------------------------- latent model
# Deliberately moderate effects; this is a test dataset, not a result.
psr = rng.normal(0, 1, N)
disc = rng.normal(0, 1, N)
used_brand = rng.random(N) < 0.62
cred = 0.45 * psr + 0.20 * disc + rng.normal(0, np.sqrt(1 - 0.45**2 - 0.20**2), N)
bt = 0.40 * cred + 0.35 * (used_brand - used_brand.mean()) + rng.normal(0, 0.85, N)
style = rng.normal(0, 0.35, N)  # acquiescence / scale-use differences between people

latent = {"PSR": (psr, 4.3), "DISC": (disc, 3.7), "CRED": (cred, 4.5), "BT": (bt, 4.8)}
loadings = {"1": 0.85, "2": 0.80, "3": 0.72}


def likert(mu, lat, load):
    x = mu + 1.35 * load * lat + style + rng.normal(0, 0.75, N)
    return np.clip(np.round(x), 1, 7).astype(int)


scores = {}
for code, *_ in ITEMS:
    construct, k = code[:-1], code[-1]
    lat, mu = latent[construct]
    scores[code] = likert(mu, lat, loadings[k])

seen_sponsored = np.where(rng.random(N) < 0.90, "Oui", "Non")
follows = np.where(rng.random(N) < 0.96, "Oui", "Non")

# A few deliberate data-quality problems, so the cleaning step can be tested.
notes = [""] * N
for i in rng.choice(N, 3, replace=False):  # straight-liners
    v = int(rng.choice([4, 7]))
    for code, *_ in ITEMS:
        scores[code][i] = v
    notes[i] = f"Straight-liner (toutes les échelles = {v}) – à exclure au nettoyage"
for i in np.where(seen_sponsored == "Non")[0]:
    for code in ("DISC1", "DISC2", "DISC3"):
        scores[code][i] = int(rng.integers(1, 8))
    notes[i] = (notes[i] + "; " if notes[i] else "") + "N'a jamais vu de contenu sponsorisé mais a dû répondre au bloc divulgation (pas de logique de saut)"
for i in np.where(follows == "Non")[0]:
    notes[i] = (notes[i] + "; " if notes[i] else "") + "Ne suit aucun créateur mais a dû répondre à tout (pas de logique de saut)"

creator_counter, brand_counter = {}, {}
creator_txt, brand_txt = [], []
for c in cat:
    creator_counter[c] = creator_counter.get(c, 0) + 1
    creator_txt.append(f"[SIM] Créateur·rice {c.lower()} #{rng.integers(1, 6)}")
    brand_txt.append(f"[SIM] {CATEGORIES[c]} #{rng.integers(1, 5)}")

# ---------------------------------------------------------------- rows
rows = []
for i in range(N):
    r = {
        "SOURCE": SIM,
        "ID": f"SIM-{i + 1:03d}",
        "profil_age": int(ages[i]),
        "profil_ville": city[i],
        "profil_occupation": occ[i],
        "profil_niveau_etudes": edu[i],
        "profil_langues": langs[i],
        "profil_temps_instagram": insta[i],
        "profil_categorie_createur": cat[i],
        "Q_consentement": "J'ai 18 ans ou plus et je continue.",
        "Q_suit_createur": follows[i],
        "Q_nom_createur": creator_txt[i],
        "Q_vu_contenu_marque": seen_sponsored[i],
    }
    for code in ("PSR1", "PSR2", "PSR3", "DISC1", "DISC2", "DISC3", "CRED1", "CRED2", "CRED3"):
        r[code] = int(scores[code][i])
    r["Q_marque"] = brand_txt[i]
    r["Q_achete_marque"] = "Oui" if used_brand[i] else "Non"
    for code in ("BT1", "BT2", "BT3"):
        r[code] = int(scores[code][i])
    r["Q_genre"] = gender[i]
    r["Q_18_34"] = "Oui"
    r["Q_pays"] = "Maroc"
    r["note_simulation"] = notes[i]
    rows.append(r)

cols = list(rows[0].keys())

# ---------------------------------------------------------------- CSV with the form's own column headers
FORM_HEADERS = {
    "Q_consentement": "Salut ! et merci de votre intérêt. (consentement)",
    "Q_suit_createur": "Suivez-vous régulièrement au moins un créateur ou une créatrice de contenu sur Instagram ?",
    "Q_nom_createur": "Comment s'appelle cette personne",
    "Q_vu_contenu_marque": "Avez-vous déjà vu cette personne publier un contenu qui met en avant une marque ?",
    "Q_marque": "Quelle est cette marque ?",
    "Q_achete_marque": "Avez-vous déjà acheté ou utilisé cette marque ?",
    "Q_genre": "Pour finir ! Vous êtes ?",
    "Q_18_34": "Avez-vous entre 18 et 34 ans?",
    "Q_pays": "Dans quel pays résidez-vous actuellement ?",
}
FORM_HEADERS.update({code: text for code, _, text, _ in ITEMS})
form_cols = ["SOURCE", "ID"] + [c for c in cols if c.startswith("Q_") or c in FORM_HEADERS]
with open(OUT / "SIMULE_reponses_format_google_forms.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow([FORM_HEADERS.get(c, c) for c in form_cols])
    for r in rows:
        w.writerow([r[c] for c in form_cols])

# ---------------------------------------------------------------- jamovi-ready CSV (short variable names)
JAMOVI_NAMES = {
    "SOURCE": "source", "ID": "id", "Q_consentement": "consentement", "Q_suit_createur": "suit_createur",
    "Q_nom_createur": "nom_createur", "Q_vu_contenu_marque": "vu_sponsor", "Q_marque": "marque",
    "Q_achete_marque": "achete_marque", "Q_genre": "genre", "Q_18_34": "age_18_34", "Q_pays": "pays",
}
jamovi_cols = form_cols + ["note_simulation"]
with open(OUT / "SIMULE_jamovi.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([JAMOVI_NAMES.get(c, c) for c in jamovi_cols])
    for r in rows:
        w.writerow([r[c] for c in jamovi_cols])

# ---------------------------------------------------------------- quick sanity stats
def alpha(codes):
    m = np.array([[r[c] for c in codes] for r in rows], float)
    k = m.shape[1]
    return k / (k - 1) * (1 - m.var(axis=0, ddof=1).sum() / m.sum(axis=1).var(ddof=1))


stats = {}
for cons in ("PSR", "DISC", "CRED", "BT"):
    codes = [f"{cons}{k}" for k in "123"]
    mean = np.mean([[r[c] for c in codes] for r in rows])
    stats[cons] = (alpha(codes), mean)
comp = {cons: np.array([np.mean([r[f"{cons}{k}"] for k in "123"]) for r in rows]) for cons in stats}
corr = np.corrcoef(np.array([comp[c] for c in stats]))

# ---------------------------------------------------------------- Excel
wb = Workbook()
red = PatternFill("solid", fgColor="FDE2E1")
bold = Font(bold=True)

ws = wb.active
ws.title = "LISEZ-MOI"
readme = [
    ("⚠ DONNÉES SIMULÉES – AUCUN VRAI RÉPONDANT ⚠", True),
    ("", False),
    ("Ces 100 « répondants » ont été générés par ordinateur. Ce ne sont pas de vraies personnes.", False),
    ("Ils ne doivent JAMAIS être intégrés aux vraies réponses, ni présentés comme données de la thèse.", False),
    ("These 100 respondents are computer-generated. Never mix them with real responses or report them as thesis data.", False),
    ("", False),
    ("À quoi ça sert :", True),
    ("• Tester le questionnaire (formulation, durée, logique) avant de le diffuser davantage.", False),
    ("• Construire dès maintenant le pipeline d'analyse (nettoyage, alpha de Cronbach, AFC, PLS-SEM / SmartPLS, SPSS)", False),
    ("  puis remplacer ces lignes par les vraies réponses exportées de Google Forms.", False),
    ("", False),
    ("Comment les données ont été générées :", True),
    (f"• Profils : {ages.min()}–{ages.max()} ans ({int((ages <= 25).sum())} ont 25 ans ou moins), {int((gender == 'Femme').sum())} femmes / {int((gender == 'Homme').sum())} hommes, villes pondérées selon la population, occupation selon l'âge.", False),
    ("• Modèle latent volontairement modéré : Relation parasociale → Confiance créateur (β≈0,45) ; Divulgation → Confiance créateur (β≈0,20) ;", False),
    ("  Confiance créateur → Confiance marque (β≈0,40) ; avoir utilisé la marque augmente la confiance marque.", False),
    ("  Ces effets sont INVENTÉS pour que les tests statistiques tournent. Ils ne disent rien de la réalité.", False),
    ("• Problèmes de qualité ajoutés exprès (voir colonne note_simulation) : 3 straight-liners, des répondants qui ne suivent", False),
    ("  aucun créateur ou n'ont jamais vu de contenu sponsorisé mais répondent quand même (le formulaire n'a pas de logique de saut).", False),
    ("• Les noms de créateurs et de marques sont des étiquettes [SIM] génériques, pas de vraies personnes ni de vraies marques.", False),
    ("", False),
    ("Vérification rapide (sur ces données simulées) :", True),
]
for cons, (a, m) in stats.items():
    readme.append((f"  {cons} : alpha de Cronbach = {a:.2f}, moyenne = {m:.2f}/7", False))
names = list(stats)
readme.append(("  Corrélations entre scores moyens : " + ", ".join(
    f"{names[i]}–{names[j]} = {corr[i, j]:.2f}" for i in range(4) for j in range(i + 1, 4)), False))
for i, (txt, b) in enumerate(readme, 1):
    c = ws.cell(row=i, column=1, value=txt)
    if b:
        c.font = Font(bold=True, size=12 if i == 1 else 11, color="C00000" if i == 1 else None)
ws.column_dimensions["A"].width = 140

ws = wb.create_sheet("Données SIMULÉES")
ws.append(cols)
for c in ws[1]:
    c.font = bold
for r in rows:
    ws.append([r[c] for c in cols])
for row in ws.iter_rows(min_row=2, max_col=1):
    row[0].fill = red
ws.freeze_panes = "C2"
for i, c in enumerate(cols, 1):
    ws.column_dimensions[get_column_letter(i)].width = max(9, min(48, len(c) + 3))
ws.column_dimensions["A"].width = 30
ws.auto_filter.ref = ws.dimensions

ws = wb.create_sheet("Codebook")
ws.append(["Code", "Construit", "Question (texte exact du formulaire)", "Échelle"])
for c in ws[1]:
    c.font = bold
for code, cons, text, scale in ITEMS:
    ws.append([code, cons, text, scale])
for code, text in FORM_HEADERS.items():
    if code.startswith("Q_"):
        ws.append([code, "Filtre / descriptif", text, "Oui / Non, texte libre ou choix"])
ws.append(["profil_*", "Profil simulé", "Champs descriptifs des personas (ne sont PAS dans le formulaire)", ""])
ws.append(["note_simulation", "Contrôle qualité", "Explique les lignes problématiques ajoutées exprès", ""])
for col, wdt in zip("ABCD", (16, 28, 90, 45)):
    ws.column_dimensions[col].width = wdt
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")

wb.save(OUT / "SIMULE_100_personas_questionnaire_instagram_maroc.xlsx")

print({k: (round(a, 2), round(m, 2)) for k, (a, m) in stats.items()})
print(np.round(corr, 2))
print("follows Non:", int((follows == "Non").sum()), "seen Non:", int((seen_sponsored == "Non").sum()),
      "used brand:", int(used_brand.sum()), "F:", int((gender == "Femme").sum()),
      "age<=25:", int((ages <= 25).sum()), "age range:", ages.min(), ages.max())
