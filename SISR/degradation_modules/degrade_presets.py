PRESETS = {
    'test5+chroabb': {
        'description': 'Exported from Image Script Lab.',
        'steps': [
            {'op': 'chroma_overshoot', 'edge_threshold': (50, 50), 'edge_radius': (5.0, 5.0), 'saturation_boost': (6.8, 6.8), 'probability': 1.0},
            {'op': 'gaussian_blur', 'radius': (2, 2), 'probability': 1.0},
            {'op': 'unsharp_mask', 'radius': (2, 2), 'percent': (580, 580), 'threshold': (0, 0), 'probability': 1.0},
            {'op': 'lighten_bloom', 'blur_radius': (1.6, 1.6), 'strength': (-12.0, -12.0), 'probability': 1.0},
            {'op': 'lighten_bloom', 'blur_radius': (2.6, 2.6), 'strength': (1.0, 1.0), 'probability': 1.0},
            {'op': 'echo', 'echo_radius': (15, 15), 'echo_opacity': (0.45, 0.45), 'darken_opacity': (0.0, 0.0), 'probability': 1.0},
            {'op': 'gaussian_blur', 'radius': (1, 1), 'probability': 1.0},
            {'op': 'jpeg', 'quality': (25, 25), 'probability': 1.0},
            {'op': 'unsharp_mask', 'radius': (2, 2), 'percent': (150, 150), 'threshold': (0, 0), 'probability': 1.0},
            {'op': 'chroma', 'blur_radius': (5.25, 5.25), 'axis': ['h'], 'shift': (2, 2), 'probability': 1.0},
            {'op': 'chromatic_aberration', 'channel': ['g'], 'axis': ['x'], 'strength': (-1.0, -1.0), 'compensation_ratio': (0.3333333333333333, 0.3333333333333333), 'probability': 1.0},
        ],
    },
    'testovershoot': {
        'description': 'Exported from Image Script Lab.',
        'steps': [
            {'op': 'chroma_overshoot', 'edge_threshold': (40, 40), 'edge_radius': (5.0, 5.0), 'saturation_boost': (6.8, 6.8), 'probability': 1.0},
            {'op': 'jpeg', 'quality': (75, 75), 'probability': 1.0},
        ],
    },
}
