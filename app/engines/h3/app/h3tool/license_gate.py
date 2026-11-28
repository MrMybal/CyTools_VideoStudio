"""Personal confirmation of the MiniMax H3 licence before any generation or download.

The licence excludes the EU, the UK, South Korea and the USA from its territory; people
there need a separate licence from MiniMax. The Tool cannot know where its user or the
GPU machine is, so it records the basis the user states, with the date, and refuses to
generate until one is recorded. The confirmation is given in the interface only: no
operation parameter can set it, so an AI client cannot accept the licence for the user.
"""
import json
import time

from . import SETTINGS

PATH = SETTINGS / 'license.json'
BASES = {
    'minimax_license': 'I hold a licence from MiniMax covering my location and the GPU machine.',
    'applicable_territory': 'Both I and the GPU machine are in the Applicable Territory of the licence.',
}


def state():
    try:
        data = json.loads(PATH.read_text(encoding='utf-8'))
        if data.get('confirmed') and data.get('basis') in BASES:
            return data
    except (OSError, ValueError):
        pass
    return {'confirmed': False}


def confirmed():
    return bool(state().get('confirmed'))


def confirm(basis, reference=''):
    if basis not in BASES:
        raise ValueError('Choose the basis on which you may use the weights.')
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps({'confirmed': True, 'basis': basis, 'statement': BASES[basis],
                                'reference': reference[:200], 'at': time.strftime('%Y-%m-%dT%H:%M:%S')},
                               indent=2), encoding='utf-8')


def revoke():
    PATH.unlink(missing_ok=True)
