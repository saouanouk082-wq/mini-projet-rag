"""Étapes 1 et 2 : lecture des documents, découpage et association des métadonnées."""
import csv
import io
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def lire_texte(chemin: Path) -> str:
    """Lit un fichier texte en détectant l'encodage (le corpus est en UTF-16)."""
    brut = Path(chemin).read_bytes()
    if brut.startswith((b"\xff\xfe", b"\xfe\xff")):
        texte = brut.decode("utf-16")
    else:
        try:
            texte = brut.decode("utf-8-sig")
        except UnicodeDecodeError:
            texte = brut.decode("cp1252")
    return texte.replace("\r\n", "\n").replace("\u00a0", " ")


def lire_csv(chemin: Path) -> list[dict]:
    """Lit un CSV, y compris les lignes entièrement mises entre guillemets par un tableur.

    Exemple de ligne réparée : "Q01,Puis-je ... ?,""Non, sauf ..."",DOC-002,standard";
    """
    lignes = []
    for ligne in csv.reader(io.StringIO(lire_texte(chemin))):
        if not any(c.strip(" ;") for c in ligne):
            continue
        if len(ligne) == 1 or (len(ligne) == 2 and not ligne[1].strip(" ;")):
            ligne = next(csv.reader([ligne[0].rstrip(";")]))
        lignes.append([c.strip().rstrip(";").strip() for c in ligne])
    entete, *corps = lignes
    for ligne in corps:
        if len(ligne) != len(entete):
            raise ValueError(f"{chemin} : ligne illisible {ligne}")
    return [dict(zip(entete, ligne)) for ligne in corps]


def sections(markdown: str) -> list[tuple[str, str]]:
    """Découpe un document sur ses titres « ## ». L'en-tête (titre, version) est écarté :
    ces informations sont déjà dans metadata.csv."""
    morceaux = re.split(r"^##\s+(.+)$", markdown, flags=re.M)
    if len(morceaux) == 1:
        return [("Document", re.sub(r"^#\s+.*$", "", markdown, flags=re.M).strip())]
    return [(morceaux[i].strip(), " ".join(morceaux[i + 1].split()))
            for i in range(1, len(morceaux), 2)]


def bloc(section: str, texte: str) -> str:
    return f"## {section}\n{texte}"


def decouper(markdown: str, mode="groupe", mini=300, maxi=800) -> list[dict]:
    """Produit les passages.

    - "section" : un passage par section ;
    - "groupe"  : les sections voisines trop courtes sont réunies pour atteindre `mini`,
      sans dépasser `maxi`. Un reliquat final trop court rejoint le passage précédent.
    """
    coupeur = RecursiveCharacterTextSplitter(chunk_size=maxi - 100, chunk_overlap=80,
                                             separators=[". ", " ", ""])
    unites = [(s, bloc(s, t)) for s, brut in sections(markdown) if brut
              for t in (coupeur.split_text(brut) if len(brut) > maxi - 100 else [brut])]
    if mode == "section":
        return [{"sections": [s], "texte": t} for s, t in unites]

    groupes: list[dict] = []
    for s, t in unites:
        if groupes:
            dernier = groupes[-1]
            if len(dernier["texte"]) < mini and len(dernier["texte"]) + len(t) + 2 <= maxi:
                dernier["sections"].append(s)
                dernier["texte"] += "\n\n" + t
                continue
        groupes.append({"sections": [s], "texte": t})
    if len(groupes) > 1 and len(groupes[-1]["texte"]) < mini:
        fin, avant = groupes[-1], groupes[-2]
        if len(avant["texte"]) + len(fin["texte"]) + 2 <= maxi:
            avant["sections"] += fin["sections"]
            avant["texte"] += "\n\n" + fin["texte"]
            groupes.pop()
    return groupes


def charger_passages(corpus, mode="groupe", mini=300, maxi=800) -> list[Document]:
    """Retourne les passages, chacun avec les métadonnées de son document d'origine."""
    corpus = Path(corpus)
    passages = []
    for meta in lire_csv(corpus / "metadata.csv"):
        chemin = corpus / meta["fichier"]
        for n, p in enumerate(decouper(lire_texte(chemin), mode, mini, maxi), 1):
            passages.append(Document(
                page_content=p["texte"],
                metadata={**meta, "fichier": chemin.name, "sections": " | ".join(p["sections"]),
                          "passage_id": f"{meta['document_id']}-P{n}"}))
    return passages


def charger_questions(chemin) -> list[dict]:
    return lire_csv(Path(chemin))
