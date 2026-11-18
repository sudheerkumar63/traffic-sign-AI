import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

def create_app_identity():
    # Base canvas 1024x1024
    size = 1024
    
    # --- 1. Generate Full Icon (Background + Sign + AI Camera) ---
    full_img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(full_img)
    
    # 1.1 Dark Navy Blue Background with subtle radial glow
    bg_img = Image.new("RGBA", (size, size), (9, 13, 26, 255)) # #090D1A
    bg_draw = ImageDraw.Draw(bg_img)
    
    # Subtle radial gradient center glow in deep cyan/navy
    center_x, center_y = size // 2, size // 2
    for r in range(480, 0, -8):
        alpha = int(55 * (1.0 - r / 480))
        # subtle dark electric blue glow (#0C305E)
        bg_draw.ellipse(
            [center_x - r, center_y - r, center_x + r, center_y + r],
            fill=(14, 42, 85, alpha)
        )
    
    # Rounded rectangle background mask for standard icon
    corner_radius = 230
    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle([20, 20, size - 20, size - 20], radius=corner_radius, fill=255)
    
    # Apply rounded mask to bg
    full_icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    full_icon.paste(bg_img, (0, 0), mask)
    
    # --- 2. Foreground Layer (Traffic Sign + AI Camera Reticle) ---
    # Centered in 1024x1024 canvas, safe area is inside circle of radius 330
    fg_img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    fg_draw = ImageDraw.Draw(fg_img)
    
    # 2.1 AI Camera Bounding Reticle (Futuristic Cyan Brackets)
    bracket_color = (56, 189, 248, 240) # Electric Sky Blue #38BDF8
    bracket_w = 16
    bracket_len = 80
    b_margin = 170
    left, top, right, bottom = b_margin, b_margin, size - b_margin, size - b_margin
    
    # Top-Left Bracket
    fg_draw.line([(left, top), (left + bracket_len, top)], fill=bracket_color, width=bracket_w)
    fg_draw.line([(left, top), (left, top + bracket_len)], fill=bracket_color, width=bracket_w)
    # Top-Right Bracket
    fg_draw.line([(right, top), (right - bracket_len, top)], fill=bracket_color, width=bracket_w)
    fg_draw.line([(right, top), (right, top + bracket_len)], fill=bracket_color, width=bracket_w)
    # Bottom-Left Bracket
    fg_draw.line([(left, bottom), (left + bracket_len, bottom)], fill=bracket_color, width=bracket_w)
    fg_draw.line([(left, bottom), (left, bottom - bracket_len)], fill=bracket_color, width=bracket_w)
    # Bottom-Right Bracket
    fg_draw.line([(right, bottom), (right - bracket_len, bottom)], fill=bracket_color, width=bracket_w)
    fg_draw.line([(right, bottom), (right, bottom - bracket_len)], fill=bracket_color, width=bracket_w)
    
    # Reticle tracking corner dots
    dot_r = 8
    for px, py in [(left, top), (right, top), (left, bottom), (right, bottom)]:
        fg_draw.ellipse([px - dot_r, py - dot_r, px + dot_r, py + dot_r], fill=(0, 240, 255, 255))
        
    # AI Camera Scan Target Crosshairs (subtle dashed horizontal & vertical lines)
    grid_color = (56, 189, 248, 60)
    fg_draw.line([(center_x - 320, center_y), (center_x - 220, center_y)], fill=grid_color, width=6)
    fg_draw.line([(center_x + 220, center_y), (center_x + 320, center_y)], fill=grid_color, width=6)
    fg_draw.line([(center_x, center_y - 320), (center_x, center_y - 220)], fill=grid_color, width=6)
    fg_draw.line([(center_x, center_y + 220), (center_x, center_y + 320)], fill=grid_color, width=6)

    # 2.2 Traffic Sign Base: Octagonal Regulatory Sign (Stop / Attention Sign)
    # Scaled gracefully inside reticle
    oct_radius = 210
    angles = [math.radians(22.5 + i * 45) for i in range(8)]
    oct_points = [(center_x + oct_radius * math.cos(a), center_y + oct_radius * math.sin(a)) for a in angles]
    
    # Outer Glow for the sign
    glow_points = [(center_x + (oct_radius + 12) * math.cos(a), center_y + (oct_radius + 12) * math.sin(a)) for a in angles]
    fg_draw.polygon(glow_points, fill=(225, 29, 72, 90)) # Rose-red glow
    
    # Red Sign Body (#E11D48 / #DC2626)
    fg_draw.polygon(oct_points, fill=(225, 29, 72, 255))
    
    # Inner White Border Ring
    inner_oct_radius = 186
    inner_white_pts = [(center_x + inner_oct_radius * math.cos(a), center_y + inner_oct_radius * math.sin(a)) for a in angles]
    fg_draw.polygon(inner_white_pts, outline=(255, 255, 255, 255), fill=(225, 29, 72, 255), width=10)

    # Inner Dark Core for Camera & Neural Sign Symbol
    core_radius = 135
    core_pts = [(center_x + core_radius * math.cos(a), center_y + core_radius * math.sin(a)) for a in angles]
    fg_draw.polygon(core_pts, fill=(15, 23, 42, 255)) # Dark Navy Core #0F172A
    
    # 2.3 AI Camera Lens & Sensor Eye in Center
    # Outer Camera Lens Ring
    lens_r = 95
    fg_draw.ellipse(
        [center_x - lens_r, center_y - lens_r, center_x + lens_r, center_y + lens_r],
        outline=(56, 189, 248, 255),
        fill=(10, 18, 38, 255),
        width=8
    )
    
    # Camera Aperture / Neural Iris
    iris_r = 65
    fg_draw.ellipse(
        [center_x - iris_r, center_y - iris_r, center_x + iris_r, center_y + iris_r],
        fill=(14, 165, 233, 255) # Electric Blue #0EA5E9
    )
    
    # Deep pupil with glass reflection
    pupil_r = 38
    fg_draw.ellipse(
        [center_x - pupil_r, center_y - pupil_r, center_x + pupil_r, center_y + pupil_r],
        fill=(4, 10, 24, 255)
    )
    # Optical lens catchlight / highlight
    fg_draw.ellipse([center_x - 22, center_y - 24, center_x - 8, center_y - 10], fill=(255, 255, 255, 230))
    fg_draw.ellipse([center_x + 12, center_y + 12, center_x + 18, center_y + 18], fill=(255, 255, 255, 140))
    
    # 2.4 Forward Navigation Highway / Speed Vector (Rising from bottom through sign)
    road_pts = [
        (center_x - 20, center_y + 130),
        (center_x + 20, center_y + 130),
        (center_x + 6, center_y + 98),
        (center_x - 6, center_y + 98)
    ]
    fg_draw.polygon(road_pts, fill=(255, 255, 255, 240))
    
    # 2.5 "AI" Badge Pill at bottom of the sign
    badge_w, badge_h = 130, 44
    badge_x = center_x - badge_w // 2
    badge_y = center_y + 155
    fg_draw.rounded_rectangle(
        [badge_x, badge_y, badge_x + badge_w, badge_y + badge_h],
        radius=14,
        fill=(14, 165, 233, 255),
        outline=(255, 255, 255, 230),
        width=3
    )
    
    # Render "AI" letters manually with crisp geometry
    # A: Left slant, right slant, crossbar
    ax = center_x - 28
    ay = badge_y + 10
    fg_draw.line([(ax, ay + 24), (ax + 10, ay)], fill=(255, 255, 255, 255), width=5)
    fg_draw.line([(ax + 10, ay), (ax + 20, ay + 24)], fill=(255, 255, 255, 255), width=5)
    fg_draw.line([(ax + 4, ay + 15), (ax + 16, ay + 15)], fill=(255, 255, 255, 255), width=4)
    # I: Center line, top serif, bottom serif
    ix = center_x + 16
    fg_draw.line([(ix, ay), (ix + 16, ay)], fill=(255, 255, 255, 255), width=4)
    fg_draw.line([(ix + 8, ay), (ix + 8, ay + 24)], fill=(255, 255, 255, 255), width=5)
    fg_draw.line([(ix, ay + 24), (ix + 16, ay + 24)], fill=(255, 255, 255, 255), width=4)
    
    # --- 3. Composite Master Icons ---
    # Standard square icon
    standard_icon = full_icon.copy()
    standard_icon.paste(fg_img, (0, 0), fg_img)
    
    # Round icon (circle mask)
    round_mask = Image.new("L", (size, size), 0)
    rm_draw = ImageDraw.Draw(round_mask)
    rm_draw.ellipse([20, 20, size - 20, size - 20], fill=255)
    round_icon = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    round_bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    round_bg.paste(bg_img, (0, 0), round_mask)
    round_icon.paste(round_bg, (0, 0))
    round_icon.paste(fg_img, (0, 0), fg_img)
    # Trim round icon to circle
    round_final = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    round_final.paste(round_icon, (0, 0), round_mask)
    
    # --- 4. Adaptive Icon Layers (432x432) ---
    # Android adaptive icons standard canvas is 432x432 (108dp)
    # Foreground centered with 288x288 safe zone (66%)
    adaptive_bg = bg_img.resize((432, 432), Image.Resampling.LANCZOS)
    # For foreground, scale fg_img so that content is well within the 288x288 center circle
    # Original 1024 content has extent ~700x700. Scale to ~290x290
    fg_scaled = fg_img.resize((432, 432), Image.Resampling.LANCZOS)
    
    # --- 5. Export to Android Resource Directories ---
    res_base = os.path.abspath("mobile/android/app/src/main/res")
    
    # Directory sizes map
    sizes = {
        "mipmap-mdpi": 48,
        "mipmap-hdpi": 72,
        "mipmap-xhdpi": 96,
        "mipmap-xxhdpi": 144,
        "mipmap-xxxhdpi": 192,
    }
    
    for folder, px in sizes.items():
        folder_path = os.path.join(res_base, folder)
        os.makedirs(folder_path, exist_ok=True)
        
        # ic_launcher.png
        icon_resized = standard_icon.resize((px, px), Image.Resampling.LANCZOS)
        icon_resized.save(os.path.join(folder_path, "ic_launcher.png"), "PNG")
        
        # ic_launcher_round.png
        round_resized = round_final.resize((px, px), Image.Resampling.LANCZOS)
        round_resized.save(os.path.join(folder_path, "ic_launcher_round.png"), "PNG")
        print(f"Generated {folder}/ic_launcher.png & ic_launcher_round.png ({px}x{px})")
        
    # Adaptive Icon folders (res/mipmap-anydpi-v26 and res/drawable)
    anydpi_path = os.path.join(res_base, "mipmap-anydpi-v26")
    os.makedirs(anydpi_path, exist_ok=True)
    
    drawable_path = os.path.join(res_base, "drawable")
    os.makedirs(drawable_path, exist_ok=True)
    
    # Save adaptive foreground and background
    adaptive_bg.save(os.path.join(drawable_path, "ic_launcher_background.png"), "PNG")
    fg_scaled.save(os.path.join(drawable_path, "ic_launcher_foreground.png"), "PNG")
    print("Saved drawable/ic_launcher_background.png & ic_launcher_foreground.png (432x432)")
    
    # --- 6. Splash Screen Logo ---
    # Centered high-resolution splash emblem (400x400)
    splash_logo = fg_img.resize((380, 380), Image.Resampling.LANCZOS)
    splash_logo.save(os.path.join(drawable_path, "splash_logo.png"), "PNG")
    print("Saved drawable/splash_logo.png for branding splash screen")
    
    # Save master high-res preview in uploads
    os.makedirs("uploads", exist_ok=True)
    standard_icon.save("uploads/app_icon_preview.png", "PNG")
    print("Saved uploads/app_icon_preview.png for visual verification")

if __name__ == "__main__":
    create_app_identity()
