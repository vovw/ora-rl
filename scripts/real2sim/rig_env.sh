# Read only the supported settings. Exported variables take precedence.
settings="$(dirname "${BASH_SOURCE[0]}")/../../.real2sim.local"
if [[ -f $settings ]]; then
    while IFS='=' read -r key value; do
        case "$key" in
            ORA_SSH_HOST|YAM_TOP_SERIAL|YAM_LEFT_SERIAL|YAM_RIGHT_SERIAL)
                if [[ -z ${!key:-} ]]; then export "$key=$value"; fi ;;
        esac
    done < "$settings"
    unset key value
fi
unset settings
