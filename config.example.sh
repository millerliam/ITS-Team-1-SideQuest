# Copy to config.sh, fill in, then:  source config.sh
# Never commit config.sh or share it - it holds credentials.

# Mist: read-only token (Org > Settings > API Token, "Observer" role is enough)
export MIST_TOKEN="paste-token-here"
# Match your portal URL: manage.mist.com -> api.mist.com, manage.gc1.mist.com -> api.gc1.mist.com,
# manage.ac2.mist.com -> api.ac2.mist.com, manage.eu.mist.com -> api.eu.mist.com
export MIST_HOST="api.mist.com"
# export MIST_ORG_ID=""        # only needed if your token can see more than one org

# SolarWinds (a read-only Orion account is enough)
export SW_HOST="your-orion-server"
export SW_USER="domain\\username"
export SW_PASS="password"
# export SW_VERIFY_TLS="true"  # if the Orion server has a trusted cert

# Where all data gets saved
export DATA_DIR="$HOME/netdata"
