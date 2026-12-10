"""Compare automatic and manual panels on the same frozen candidates."""


def comparison(manual, automatic):
    """Pair the exact frozen candidates and keep unknown outcomes out of agreement."""
    for key in ('instance', 'base_commit', 'production_patch_sha256', 'image_id'):
        if manual[key] != automatic[key]:
            raise ValueError(f'Panels differ in {key}')

    def rows(report):
        return {(row['candidate'], row['candidate_sha256']): row for row in report['candidates']}

    def evidence(report, row, role, positive, negative):
        variants = [variant for variant in report['variants'] if variant['role'] == role]
        outcomes = [row['variants'].get(variant['id'], {}).get('outcome')
                    if variant['status'] == 'calibrated' else None for variant in variants]
        if positive in outcomes:
            return True
        return False if outcomes and all(result == negative for result in outcomes) else None

    manual_rows, automatic_rows = rows(manual), rows(automatic)
    if manual_rows.keys() != automatic_rows.keys():
        raise ValueError('Panels must evaluate identical frozen candidate rows')
    result = {'instance': manual['instance'], 'manual_status': manual['status'],
              'automatic_status': automatic['status'], 'manual_panel_sha256': manual['panel_sha256'],
              'automatic_panel_sha256': automatic['panel_sha256'], 'candidate_comparisons': []}
    for key in manual_rows:
        row = {'candidate': key[0], 'candidate_sha256': key[1]}
        row['validation_profiles'] = {'manual': manual_rows[key].get('validation_profile'),
                                      'automatic': automatic_rows[key].get('validation_profile')}
        for label, role, positive, negative in (
            ('detects_partial', 'partial_fix', 'rejected', 'accepted'),
            ('rejects_control', 'accepted_control', 'rejected', 'accepted'),
        ):
            left = evidence(manual, manual_rows[key], role, positive, negative)
            right = evidence(automatic, automatic_rows[key], role, positive, negative)
            row[label] = {'manual': left, 'automatic': right,
                          'agrees': left == right if left is not None and right is not None else None}
        result['candidate_comparisons'].append(row)
    for label in ('detects_partial', 'rejects_control'):
        decisions = [row[label]['agrees'] for row in result['candidate_comparisons']]
        result[label] = {'agreements': decisions.count(True), 'disagreements': decisions.count(False),
                         'unmeasured': decisions.count(None)}
    return result
