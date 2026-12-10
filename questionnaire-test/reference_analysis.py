"""Run, in Python, the same analyses the jamovi guide walks through, so the
numbers jamovi shows can be checked against these.

Usage: python3 reference_analysis.py SIMULE_jamovi.csv
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

df = pd.read_csv(sys.argv[1])
SCALES = {s: [f"{s}{k}" for k in "123"] for s in ("PSR", "DISC", "CRED", "BT")}
ITEMS = [i for v in SCALES.values() for i in v]

print(f"N au départ : {len(df)}")
keep = (df.suit_createur == "Oui") & (df.vu_sponsor == "Oui") & (df[ITEMS].std(axis=1, ddof=1) > 0)
print(f"  exclus (ne suit personne) : {(df.suit_createur != 'Oui').sum()}")
print(f"  exclus (jamais vu de contenu sponsorisé) : {(df.vu_sponsor != 'Oui').sum()}")
print(f"  exclus (straight-liners, même note partout) : {(df[ITEMS].std(axis=1, ddof=1) == 0).sum()}")
d = df[keep].copy()
print(f"N après nettoyage : {len(d)}\n")

print("Échantillon :", d.genre.value_counts().to_dict(), "| a acheté/utilisé la marque :", d.achete_marque.value_counts().to_dict(), "\n")


def cronbach(x):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


print("=== Fiabilité (Reliability Analysis) ===")
for s, items in SCALES.items():
    x = d[items]
    print(f"{s}: alpha de Cronbach = {cronbach(x):.3f}   moyenne = {x.mean(axis=1).mean():.2f}   ET = {x.mean(axis=1).std(ddof=1):.2f}")
    for it in items:
        rest = x.drop(columns=it).sum(axis=1)
        r = np.corrcoef(x[it], rest)[0, 1]
        a_drop = cronbach(x.drop(columns=it))
        print(f"    {it}: moyenne {x[it].mean():.2f}  ET {x[it].std(ddof=1):.2f}  corrélation item-reste {r:.3f}  alpha si supprimé {a_drop:.3f}")

for s, items in SCALES.items():
    d[s] = d[items].mean(axis=1)

print("\n=== Matrice de corrélation (Pearson) ===")
names = list(SCALES)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        r, p = stats.pearsonr(d[a], d[b])
        print(f"  {a}–{b}: r = {r:.3f}, p = {p:.3f}")


def show(model, title):
    print(f"\n=== {title} ===")
    print(f"  R² = {model.rsquared:.3f}, R² ajusté = {model.rsquared_adj:.3f}, F({model.df_model:.0f}, {model.df_resid:.0f}) = {model.fvalue:.2f}, p = {model.f_pvalue:.4f}")
    z = d.copy()
    num = [c for c in model.model.exog_names if c in names]
    z[num + [model.model.endog_names]] = (z[num + [model.model.endog_names]] - z[num + [model.model.endog_names]].mean()) / z[num + [model.model.endog_names]].std(ddof=1)
    zfit = smf.ols(model.model.formula, data=z).fit()
    for term in model.params.index:
        if term == "Intercept":
            continue
        print(f"  {term:<28} B = {model.params[term]:.3f}  ES = {model.bse[term]:.3f}  t = {model.tvalues[term]:.2f}  p = {model.pvalues[term]:.4f}  β = {zfit.params[term]:.3f}")


m1 = smf.ols("CRED ~ PSR + DISC", data=d).fit()
show(m1, "Régression 1 : Confiance créateur ~ Relation parasociale + Divulgation")
m2 = smf.ols("BT ~ CRED + C(achete_marque, Treatment('Non'))", data=d).fit()
show(m2, "Régression 2 : Confiance marque ~ Confiance créateur + a utilisé la marque")

print("\n=== Médiation PSR → CRED → BT (estimations ; IC par bootstrap dans jamovi) ===")
a = smf.ols("CRED ~ PSR", data=d).fit()
b = smf.ols("BT ~ CRED + PSR", data=d).fit()
c = smf.ols("BT ~ PSR", data=d).fit()
ind = a.params.PSR * b.params.CRED
sobel_se = np.sqrt(b.params.CRED**2 * a.bse.PSR**2 + a.params.PSR**2 * b.bse.CRED**2)
print(f"  a (PSR→CRED) = {a.params.PSR:.3f}   b (CRED→BT) = {b.params.CRED:.3f}")
print(f"  effet indirect a×b = {ind:.3f} (ES méthode delta ≈ {sobel_se:.3f}, z = {ind / sobel_se:.2f})")
print(f"  effet direct c' = {b.params.PSR:.3f} (p = {b.pvalues.PSR:.3f})   effet total c = {c.params.PSR:.3f}")

print("\n=== Test t pour échantillons indépendants : Confiance marque selon achat/usage de la marque ===")
yes, no = d.loc[d.achete_marque == "Oui", "BT"], d.loc[d.achete_marque == "Non", "BT"]
t, p = stats.ttest_ind(yes, no)
sp = np.sqrt(((len(yes) - 1) * yes.var() + (len(no) - 1) * no.var()) / (len(yes) + len(no) - 2))
print(f"  Oui : M = {yes.mean():.2f} (n = {len(yes)})   Non : M = {no.mean():.2f} (n = {len(no)})")
print(f"  t de Student({len(yes) + len(no) - 2}) = {t:.2f}, p = {p:.4f}, d de Cohen = {(yes.mean() - no.mean()) / sp:.2f}")
