"""RDKit validation and paper-scoped scoring following the group's Phase 1 methods."""

from collections import defaultdict


VALIDATED_FIELDS = (
    "crop_id", "paper_id", "canonical_smiles", "status", "recognition_status",
)
REFERENCE_FIELDS = (
    "paper_id", "molecule_names", "true_canonical", "reference_status", "exact_match", "best_crop_id",
    "best_prediction", "best_tanimoto",
)
SUMMARY_FIELDS = (
    "paper_id", "reference_entries", "excluded_references", "unique_references", "wildcard_references",
    "crop_count", "valid", "wildcard", "invalid", "valid_rate",
    "unique_valid_predictions", "exactly_recovered", "exact_recovery",
    "unique_precision", "mean_best_tanimoto", "phase1_exactly_recovered",
    "phase1_exact_recovery", "recovery_change_pp",
)


def classify_smiles(smiles):
    from rdkit import Chem, rdBase

    if not smiles.strip():
        return "", "invalid"
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return "", "invalid"
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    status = "wildcard" if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()) else "valid"
    return canonical, status


def validate(predictions):
    for row in predictions:
        canonical, status = classify_smiles(row["raw_smiles"])
        yield {
            "crop_id": row["crop_id"], "paper_id": row["paper_id"],
            "canonical_smiles": canonical, "status": status,
            "recognition_status": row["recognition_status"],
        }


def rate(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def summarize(paper_id, references, predictions, matches, phase1):
    n_ref = len(matches)
    n_valid = sum(row["status"] == "valid" for row in predictions)
    n_wildcard = sum(row["status"] == "wildcard" for row in predictions)
    unique_predictions = {
        (row["paper_id"], row["canonical_smiles"]) for row in predictions if row["status"] == "valid"
    }
    n_recovered = sum(row["exact_match"] for row in matches)
    n_scored_predictions = sum(key[0] in references for key in unique_predictions)
    current = rate(n_recovered, n_ref)
    baseline_count = baseline_rate = change = None
    if phase1 and sum(int(row["unique_reference_structures"]) for row in phase1) == n_ref:
        baseline_count = sum(int(row["exactly_recovered_structures"]) for row in phase1)
        baseline_rate = rate(baseline_count, n_ref)
        if n_ref:
            change = round(100 * (n_recovered - baseline_count) / n_ref, 3)
    return {
        "paper_id": paper_id, "reference_entries": sum(references.values()),
        "unique_references": n_ref, "wildcard_references": sum(m["reference_status"] == "wildcard" for m in matches),
        "crop_count": len(predictions), "valid": n_valid,
        "wildcard": n_wildcard, "invalid": len(predictions) - n_valid - n_wildcard,
        "valid_rate": rate(n_valid, len(predictions)), "unique_valid_predictions": len(unique_predictions),
        "exactly_recovered": n_recovered if n_ref else None, "exact_recovery": current,
        "unique_precision": rate(n_recovered, n_scored_predictions) if n_ref else None,
        "mean_best_tanimoto": rate(sum(row["best_tanimoto"] for row in matches), n_ref),
        "phase1_exactly_recovered": baseline_count, "phase1_exact_recovery": baseline_rate,
        "recovery_change_pp": change,
    }


def score(paper_ids, references, validated, phase1):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    labels, raw_counts, excluded, per_paper_preds = (defaultdict(dict), defaultdict(int),
                                                    defaultdict(int), defaultdict(list))
    for reference in references:
        paper_id = reference["paperID"].strip()
        if paper_id not in paper_ids:
            continue
        raw_counts[paper_id] += 1
        canonical, status = classify_smiles(reference["canonical_SMILES"])
        # The Phase 1 denominator counts all parseable reference structures.
        if status == "invalid":
            excluded[paper_id] += 1
            continue
        _, names = labels[paper_id].setdefault(canonical, (status, []))
        if reference["name of molecule"] not in names:
            names.append(reference["name of molecule"])
    for row in validated:
        per_paper_preds[row["paper_id"]].append(row)

    all_matches, metrics = [], []
    for paper_id in paper_ids:
        predictions = per_paper_preds[paper_id]
        crop_by_smiles = {}
        for row in predictions:
            if row["status"] == "valid":
                crop_by_smiles.setdefault(row["canonical_smiles"], row["crop_id"])
        candidates = list(crop_by_smiles)
        fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(smi)) for smi in candidates]
        matches = []
        for canonical, (reference_status, names) in labels[paper_id].items():
            best, similarity = "", 0.0
            if canonical in crop_by_smiles:
                best, similarity = canonical, 1.0
            elif fingerprints:
                fingerprint = generator.GetFingerprint(Chem.MolFromSmiles(canonical))
                scores = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints)
                best_index = max(range(len(scores)), key=scores.__getitem__)
                best, similarity = candidates[best_index], scores[best_index]
            matches.append({
                "paper_id": paper_id, "molecule_names": " | ".join(names),
                "true_canonical": canonical, "reference_status": reference_status,
                "exact_match": canonical in crop_by_smiles,
                "best_crop_id": crop_by_smiles.get(best, ""), "best_prediction": best,
                "best_tanimoto": similarity,
            })
        baseline = [phase1[paper_id]] if paper_id in phase1 else []
        reference_counts = {paper_id: raw_counts[paper_id]} if matches else {}
        paper_metrics = summarize(paper_id, reference_counts, predictions, matches, baseline)
        paper_metrics.update(reference_entries=raw_counts[paper_id], excluded_references=excluded[paper_id])
        all_matches.extend(matches)
        metrics.append(paper_metrics)

    all_baseline = [phase1[p] for p in paper_ids] if all(p in phase1 for p in paper_ids) else []
    scored_counts = {p: raw_counts[p] for p in paper_ids if labels[p]}
    overall = summarize("ALL", scored_counts, validated, all_matches, all_baseline)
    overall.update(reference_entries=sum(raw_counts.values()), excluded_references=sum(excluded.values()))
    metrics.append(overall)
    return metrics, all_matches
