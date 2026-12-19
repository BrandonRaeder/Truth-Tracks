param([ValidateSet('Protect','Read')][string]$Mode,[Parameter(Mandatory=$true)][string]$Path)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Security
$purposeBytes=[Text.Encoding]::UTF8.GetBytes('TruthTracks.BlendSwap.Metadata.v1')
if ($Mode -eq 'Protect') {
    $metadataKey=[Console]::In.ReadToEnd().Trim()
    if ($metadataKey -notmatch '^bsk_live_[A-Za-z0-9_-]{16,256}$') { throw 'Invalid metadata credential format' }
    $protectedBytes=[Security.Cryptography.ProtectedData]::Protect([Text.Encoding]::UTF8.GetBytes($metadataKey),$purposeBytes,[Security.Cryptography.DataProtectionScope]::CurrentUser)
    [IO.File]::WriteAllBytes($Path,$protectedBytes)
    [Console]::Out.Write('Protected credential saved')
} else {
    $plainBytes=[Security.Cryptography.ProtectedData]::Unprotect([IO.File]::ReadAllBytes($Path),$purposeBytes,[Security.Cryptography.DataProtectionScope]::CurrentUser)
    [Console]::Out.Write([Text.Encoding]::UTF8.GetString($plainBytes))
}
