"""Current dataset fixtures generated in temporary test directories."""


def generate_test_dataset(path, *, single_variation=False):
    """Generate Full Scenarios in a temporary test directory, with provenance."""
    import hashlib
    import json
    from scenarios_experiment.dataset.generate_dataset import generate_from_export
    from scenarios_experiment.dataset.paths import SOURCE_ROOT

    generate_from_export(SOURCE_ROOT / 'dto1_scripted_full_binding', path=path)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if single_variation:
        # Keep all tasks, orders and repetitions for one supplied scenario body.
        first = records[0]['metadata']
        records = [r for r in records if all(r['metadata'][key] == first[key]
                   for key in ('scenario_id', 'variation_id'))]
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        recipe_path = path.with_suffix('.generation.json')
        recipe = json.loads(recipe_path.read_text())
        recipe['dataset_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        recipe['test_subset'] = 'first variation'
        recipe_path.write_text(json.dumps(recipe) + '\n')
    return records
