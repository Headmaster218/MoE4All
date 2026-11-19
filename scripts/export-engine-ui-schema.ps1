param([Parameter(Mandatory = $true)][string]$OutputPath)
$ErrorActionPreference = 'Stop'
# Export only defaults and public field definitions; never read saved user settings.
. (Join-Path $PSScriptRoot 'infr-dashboard-state.ps1')
# Read only the pure catalog function, without executing the launch script.
$parseTokens = $null
$parseErrors = $null
$wizardAst = [Management.Automation.Language.Parser]::ParseFile((Join-Path $PSScriptRoot 'infr-wizard.ps1'), [ref]$parseTokens, [ref]$parseErrors)
$catalogAst = $wizardAst.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Get-RecommendedModelCatalog' }, $true)
if ($null -eq $catalogAst) { throw 'Windows model catalog definition is missing.' }
. ([scriptblock]::Create($catalogAst.Extent.Text))
$state = Get-DashboardInitialState -Saved $null
$state.session_cache_dir = ''
$state.transcription_upload_dir = ''
$schema = Get-DashboardSchema -State $state
$payload = [ordered]@{
    source = 'scripts/infr-dashboard-state.ps1'
    defaults = $state
    pages = $schema.pages
    groups = $schema.groups
    fields = $schema.fields
    catalog = $schema.catalog
}
$destination = [IO.Path]::GetFullPath($OutputPath)
$parent = [IO.Path]::GetDirectoryName($destination)
if (-not (Test-Path -LiteralPath $parent -PathType Container)) { [void][IO.Directory]::CreateDirectory($parent) }
[IO.File]::WriteAllText($destination, ($payload | ConvertTo-Json -Depth 25 -Compress), [Text.UTF8Encoding]::new($false))
Write-Output ('Exported {0} Windows wizard field definitions to {1}' -f $schema.fields.Count, $destination)
