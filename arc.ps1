$exclude = @("_pycache_", ".virtual_documents", ".ipynb_checkpoints", ".git", ".github", ".turbo", ".vscode", "struct", ".nvmrc", ".syncpackrc", "arborescence.txt")

function Show-Tree {
    param(
        [string]$path,
        [string]$prefix = ""
    )

    Get-ChildItem $path | Where-Object { $exclude -notcontains $_.Name } | ForEach-Object {
        Write-Output "$prefix|-- $($_.Name)"
        if ($_.PSIsContainer) {
            Show-Tree -path $_.FullName -prefix "$prefix|   "
        }
    }
}

Show-Tree "C:\Users\pc\Downloads\movia-recommender" | Out-File "arborescence.txt"
