$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Drawing

$sourceDir = "C:\Users\31479\Desktop\figforgit\kun\f"
$outputDir = Join-Path $PSScriptRoot "assets\results"
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

$items = @(
    @{
        Source = "run_20260814_062720_075037_prompt_002_image_000_seed_42.png"
        Output = "snow_village.png"
        Label  = "snowy mountain village,`nmorning light, realistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_005_image_000_seed_42.png"
        Output = "golden_hills.png"
        Label  = "sunset over rolling hills,`ngolden light, realistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_013_image_000_seed_42.png"
        Output = "ocean_waves.png"
        Label  = "rocky seaside cliff,`ndramatic waves, realistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_020_image_000_seed_42.png"
        Output = "tropical_islands.png"
        Label  = "tropical island with turquoise water,`nrealistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_025_image_000_seed_42.png"
        Output = "aurora.png"
        Label  = "northern lights above a frozen lake,`nrealistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_006_image_000_seed_42.png"
        Output = "waterfall_canyon.png"
        Label  = "waterfall in a rocky canyon,`nnatural scenery, realistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_012_image_000_seed_42.png"
        Output = "misty_lake.png"
        Label  = "misty mountain lake at dawn,`nrealistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_023_image_000_seed_42.png"
        Output = "wheat_field.png"
        Label  = "golden wheat field under`nevening light, realistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "run_20260814_062720_075037_prompt_026_image_000_seed_42.png"
        Output = "rural_hillside.png"
        Label  = "rural hillside with scattered houses,`nrealistic"
        Color  = [System.Drawing.Color]::Black
        Size   = 42
    },
    @{
        Source = "1.jpg"
        Output = "reference.png"
        Label  = "reference"
        Color  = [System.Drawing.Color]::FromArgb(220, 0, 0)
        Size   = 58
    }
)

$imageSize = 1024
$captionHeight = 180
$canvasHeight = $imageSize + $captionHeight

foreach ($item in $items) {
    $sourcePath = Join-Path $sourceDir $item.Source
    $outputPath = Join-Path $outputDir $item.Output
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
        throw "Missing source image: $sourcePath"
    }

    $sourceImage = [System.Drawing.Image]::FromFile($sourcePath)
    $bitmap = [System.Drawing.Bitmap]::new(
        $imageSize,
        $canvasHeight,
        [System.Drawing.Imaging.PixelFormat]::Format24bppRgb
    )
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $font = [System.Drawing.Font]::new(
        "Comic Sans MS",
        [single]$item.Size,
        [System.Drawing.FontStyle]::Bold,
        [System.Drawing.GraphicsUnit]::Pixel
    )
    if ($font.Name -ne "Comic Sans MS" -or -not $font.Bold) {
        throw "Comic Sans MS Bold was not loaded correctly."
    }
    $brush = [System.Drawing.SolidBrush]::new($item.Color)
    $format = [System.Drawing.StringFormat]::new()

    try {
        $graphics.Clear([System.Drawing.Color]::White)
        $graphics.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
        $graphics.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
        $graphics.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
        $graphics.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
        $graphics.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit

        $imageRect = [System.Drawing.Rectangle]::new(0, 0, $imageSize, $imageSize)
        $graphics.DrawImage($sourceImage, $imageRect)

        $format.Alignment = [System.Drawing.StringAlignment]::Center
        $format.LineAlignment = [System.Drawing.StringAlignment]::Center
        $captionRect = [System.Drawing.RectangleF]::new(30, $imageSize, $imageSize - 60, $captionHeight)
        $graphics.DrawString($item.Label, $font, $brush, $captionRect, $format)

        $bitmap.Save($outputPath, [System.Drawing.Imaging.ImageFormat]::Png)
        Write-Output "$($item.Output)`t$($font.Name)`tBold=$($font.Bold)`t$($item.Label.Replace("`n", " / "))"
    }
    finally {
        $format.Dispose()
        $brush.Dispose()
        $font.Dispose()
        $graphics.Dispose()
        $bitmap.Dispose()
        $sourceImage.Dispose()
    }
}
