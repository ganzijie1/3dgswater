# Dot-source this file so the key exists only in the current PowerShell process.
# The prompt does not echo the key and this script never writes it to disk.
$secureTokenHubKey = Read-Host 'TokenHub API Key' -AsSecureString
$tokenHubKeyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureTokenHubKey)
try {
    $env:TOKENHUB_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($tokenHubKeyPointer)
    Write-Host 'TokenHub key is available to this PowerShell session only.'
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($tokenHubKeyPointer)
    Remove-Variable secureTokenHubKey, tokenHubKeyPointer -ErrorAction SilentlyContinue
}
