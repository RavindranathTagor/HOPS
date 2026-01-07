import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_box(ax, x, y, width, height, text, color='lightblue', edge_color='black'):
    # boxstyle is not a property of Rectangle, use FancyBboxPatch for rounded corners
    rect = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1", linewidth=1.5, edgecolor=edge_color, facecolor=color)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=9, fontweight='bold', wrap=True)
    return x + width/2, y + height/2, x + width, y + height/2, x, y + height/2, x + width/2, y

def draw_arrow(ax, x1, y1, x2, y2, connectionstyle="arc3,rad=0"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5, connectionstyle=connectionstyle))

def generate_hybrid_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')
    
    # Inputs
    draw_box(ax, 0.5, 5.5, 2, 1.2, "TLE Data\n(Orbital Elements)", color='#e1f5fe')
    draw_box(ax, 0.5, 1.5, 2, 1.2, "Space Weather\n(F10.7, Ap)", color='#fff3e0')
    
    # Physics Model
    draw_box(ax, 4, 5, 2.5, 2, "Physics Model\n(JB2008)\n\nDensity Integration", color='#c8e6c9')
    
    # ML Model
    draw_box(ax, 4, 1, 2.5, 2, "Residual Model\n(Random Forest)\n\nError Correction", color='#ffccbc')
    
    # Intermediate
    draw_box(ax, 7.5, 5.5, 1.5, 1, "Physics\nPrediction\n(t_phys)", color='#f0f4c3')
    draw_box(ax, 7.5, 1.5, 1.5, 1, "Predicted\nResidual\n(t_res)", color='#ffe0b2')
    
    # Summation
    circle = patches.Circle((10, 4), 0.4, edgecolor='black', facecolor='white', linewidth=1.5)
    ax.add_patch(circle)
    ax.text(10, 4, "+", ha='center', va='center', fontsize=24, fontweight='bold')
    
    # Output
    draw_box(ax, 10.8, 3.5, 1.2, 1, "Hybrid\nPrediction", color='#b3e5fc')

    # Arrows
    # TLE to Physics
    draw_arrow(ax, 2.5, 6.1, 4.0, 6.1)
    # TLE to ML
    draw_arrow(ax, 2.5, 6.1, 4.0, 2.5, connectionstyle="arc3,rad=-0.2") 
    
    # Weather to Physics
    draw_arrow(ax, 2.5, 2.1, 4.0, 5.5, connectionstyle="arc3,rad=-0.2")
    # Weather to ML
    draw_arrow(ax, 2.5, 2.1, 4.0, 2.1)
    
    # Physics to Pred
    draw_arrow(ax, 6.5, 6.0, 7.5, 6.0)
    
    # ML to Residual
    draw_arrow(ax, 6.5, 2.0, 7.5, 2.0)
    
    # Pred to Sum
    draw_arrow(ax, 8.25, 5.5, 10.0, 4.4)
    
    # Residual to Sum
    draw_arrow(ax, 8.25, 2.5, 10.0, 3.6)
    
    # Sum to Output
    draw_arrow(ax, 10.4, 4.0, 10.8, 4.0)
    
    plt.title("Hybrid Physics-Informed Machine Learning Architecture", fontsize=16)
    plt.tight_layout()
    plt.savefig('outputs/publication_figures/diagram_hybrid_architecture.png', dpi=300)
    plt.close()

def generate_conformal_flowchart():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')
    
    # Steps
    draw_box(ax, 0.5, 2.5, 1.5, 1, "Full Dataset", color='#e0e0e0')
    
    draw_box(ax, 3, 4, 1.5, 1, "Training Set\n(80%)", color='#bbdefb')
    draw_box(ax, 3, 2.5, 1.5, 1, "Calibration Set\n(10%)", color='#fff9c4')
    draw_box(ax, 3, 1, 1.5, 1, "Test Set\n(10%)", color='#f8bbd0')
    
    draw_box(ax, 5.5, 4, 1.5, 1, "Train Model\n(Hybrid)", color='#c8e6c9')
    
    draw_box(ax, 5.5, 2.5, 1.5, 1, "Compute\nNon-Conformity\nScores |y - ŷ|", color='#ffccbc')
    
    draw_box(ax, 8, 2.5, 1.5, 1, "Calculate\nQuantile (q)\n(1-alpha)", color='#d1c4e9')
    
    draw_box(ax, 10.5, 2.5, 2.5, 1, "Prediction Interval\nC(x) = [ŷ - q, ŷ + q]", color='#b2dfdb')
    
    # Arrows
    draw_arrow(ax, 2.0, 3.0, 3.0, 4.5)
    draw_arrow(ax, 2.0, 3.0, 3.0, 3.0)
    draw_arrow(ax, 2.0, 3.0, 3.0, 1.5)
    
    draw_arrow(ax, 4.5, 4.5, 5.5, 4.5) # Train set to Train
    draw_arrow(ax, 6.25, 4.0, 6.25, 3.5) # Model to Scores
    draw_arrow(ax, 4.5, 3.0, 5.5, 3.0) # Cal set to Scores
    
    draw_arrow(ax, 7.0, 3.0, 8.0, 3.0) # Scores to Quantile
    
    draw_arrow(ax, 9.5, 3.0, 10.5, 3.0) # Quantile to Interval
    
    # Test set connection
    draw_arrow(ax, 4.5, 1.5, 11.75, 1.5)
    draw_arrow(ax, 11.75, 1.5, 11.75, 2.5)
    
    plt.title("Split Conformal Prediction Workflow", fontsize=16)
    plt.tight_layout()
    plt.savefig('outputs/publication_figures/diagram_conformal_workflow.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    generate_hybrid_architecture_diagram()
    generate_conformal_flowchart()
    print("Diagrams generated in outputs/publication_figures/")
