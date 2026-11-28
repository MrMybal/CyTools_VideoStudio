"""Apply operator-only MiniMax H3 settings. Credentials arrive through stdin."""
import json
import sys
from pathlib import Path


def main():
    root, action = sys.argv[1:]
    sys.path.insert(0, str(Path(root) / 'app'))
    from h3tool import connection, license_gate

    value = json.load(sys.stdin)
    if action == 'connect':
        url, secret = connection.parse(value)
        connection.save('VideoStudio', url, secret)
    elif action == 'license':
        license_gate.confirm(value)
    elif action == 'revoke':
        license_gate.revoke()
    elif action in ('provider-store', 'provider-clear'):
        from h3tool.llm import credentials

        provider = value['provider']
        if provider not in credentials.ENVIRONMENT:
            raise ValueError('Unknown prompt provider.')
        if action == 'provider-store':
            credentials.store(provider, value['secret'])
        else:
            credentials.clear(provider)
    else:
        raise ValueError('Unknown MiniMax H3 setting.')


if __name__ == '__main__':
    main()
