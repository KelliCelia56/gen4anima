FOX = "a red fox sitting under a pine tree, snow, soft sunlight, anime illustration"
# Original tag strings. The benchmark landscape is excluded from calibration.
STYLE = ("masterpiece, best quality, highly detailed, anime illustration, fine lineart, detailed background, "
         "cinematic lighting, soft shadows, depth of field, subsurface scattering, rim light, volumetric lighting, "
         "sharp focus, intricate details, atmospheric perspective, ambient occlusion, saturated colors, soft focus, "
         "hand drawn, painterly, dynamic angle, wide shot, establishing shot, vanishing point, three point perspective, "
         "strong composition, rule of thirds, layered composition, detailed texture, film grain, lens flare, bokeh, "
         "sunlight, sunbeam, dappled sunlight, light particles, floating dust, wind, blue sky, white clouds, "
         "cloudy sky, horizon, gradient sky, distant mountains, scenery, outdoors, landscape, glint, reflection, "
         "backlighting, shadow, water, water surface, water ripples, light rays, sparkle, nature, flower petals, "
         "leaves, tree, grass, moss, stone path, building, window, glass, wooden fence, architecture, red roof, "
         "old town, cobblestone, river, bridge, railing, stone wall, yellow flower, white flower, potted plant, "
         "hanging sign, signboard, red lantern, power lines, stairs, rooftop, road, cloud, bird, flock of birds, "
         "butterfly, wildflowers, blue flower, falling leaves, sunset, glowing light, long shadows, golden hour, "
         "blue hour, background focus, detailed scenery, wide angle, high contrast, vibrant colors, illustration, "
         "delicate brushwork, traditional media, watercolor, subtle gradients, panoramic view, vista, forest, hill, "
         "mountain range, lake, mountain peak, valley, hillside, field, footpath, distant lights, fireflies, fog, "
         "bright sky, cloud reflection, lush vegetation, detailed foliage, soft outlines, colorful, intricate patterns")
def prompts():
    return {
        "fox": FOX,
        "short": "a steam train crossing a stone bridge in the autumn, from below, anime scenery",
        "city": "1woman, solo, adult, florist, brown hair, braid, green apron, hat, smiling, market, flower shop, " + STYLE,
        "ocean": "sea, whale, seagull, fishing boat, sailboat, lighthouse, beach, shell, sand, sunset, pier, " + STYLE[:1092].rsplit(",",1)[0],
        "music": "1man, adult, musician, violin, suit, black jacket, formal, white gloves, street performance, " + STYLE[195:],
        "long": "red fox, solo, looking at viewer, fluffy tail, orange fur, white chest, sitting, pine tree, forest, red scarf, snow, winter, snowy village, " + STYLE,
        "alt": "small orange cat resting on a wooden bench, pine forest, early morning, anime illustration",
    }
