import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Configuración para mejor visualización
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.4f}'.format)

# ============================================
# 1. CLASE PARA CARGAR DATOS Y REALIZAR EDA
# ============================================
class DatasetLoader:
    """Clase para cargar y analizar el dataset Iris"""
    
    def __init__(self):
        self.url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
        self.column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
        self.data = None
        self.X = None
        self.y = None
        self.classes = None
        
    def load_data(self):
        """Carga el dataset desde UCI"""
        print("\n📥 Cargando dataset Iris desde UCI Repository...")
        self.data = pd.read_csv(self.url, names=self.column_names)
        
        # Mapear clases a números
        self.classes = self.data['class'].unique()
        class_mapping = {cls: idx for idx, cls in enumerate(self.classes)}
        self.data['class_encoded'] = self.data['class'].map(class_mapping)
        
        # Separar características y etiquetas
        self.X = self.data.iloc[:, :-2].values  # Primeras 4 columnas
        self.y = self.data['class_encoded'].values  # Última columna codificada
        
        print("✅ Dataset cargado exitosamente!")
        return self.X, self.y
    
    def perform_eda(self):
        """Realiza Análisis Exploratorio de Datos completo"""
        print("\n" + "="*70)
        print("📊 ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
        print("="*70)
        
        # 1. Dimensiones del dataset
        print("\n1️⃣  DIMENSIONES DEL DATASET:")
        print(f"   • Número de filas: {self.data.shape[0]}")
        print(f"   • Número de atributos: {self.X.shape[1]}")
        print(f"   • Número de clases: {len(self.classes)}")
        
        # 2. Distribución de clases
        print("\n2️⃣  DISTRIBUCIÓN DE CLASES:")
        print("-" * 50)
        class_dist = self.data['class'].value_counts()
        total = len(self.data)
        for cls, count in class_dist.items():
            porcentaje = (count/total) * 100
            barra = "█" * int(porcentaje/2)
            print(f"   {cls:<20} {count:3d} muestras ({porcentaje:5.1f}%) {barra}")
        
        # 3. Estadística fundamental
        print("\n3️⃣  ESTADÍSTICA FUNDAMENTAL:")
        print("-" * 70)
        stats_data = {
            'Media': self.X.mean(axis=0),
            'Desv. Estándar': self.X.std(axis=0),
            'Mínimo': self.X.min(axis=0),
            'Máximo': self.X.max(axis=0),
            'Mediana': np.median(self.X, axis=0)
        }
        stats_df = pd.DataFrame(stats_data, index=self.column_names[:-1])
        print(stats_df.round(3))
        
        # 4. Estadística por clase
        print("\n4️⃣  ESTADÍSTICA POR CLASE:")
        for i, cls in enumerate(self.classes):
            print(f"\n   🌸 {cls}:")
            print("   " + "-" * 50)
            mask = self.y == i
            class_stats = pd.DataFrame({
                'Media': self.X[mask].mean(axis=0),
                'Desv. Estándar': self.X[mask].std(axis=0),
                'Mínimo': self.X[mask].min(axis=0),
                'Máximo': self.X[mask].max(axis=0)
            }, index=self.column_names[:-1])
            print(class_stats.round(3))
        
        return class_dist
    
    def plot_pairplots(self):
        """Genera gráficas 2D de pares de atributos"""
        print("\n📈 Generando gráficas de pares de atributos...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        markers = ['o', 's', '^']
        
        for idx, (i, j) in enumerate(pairs):
            ax = axes[idx]
            for cls_idx, cls in enumerate(self.classes):
                mask = self.y == cls_idx
                ax.scatter(self.X[mask, i], self.X[mask, j], 
                          c=colors[cls_idx], marker=markers[cls_idx],
                          label=cls.split('-')[1], alpha=0.7, 
                          edgecolors='black', linewidth=0.5, s=50)
            
            ax.set_xlabel(self.column_names[i].replace('_', ' ').title(), fontsize=10)
            ax.set_ylabel(self.column_names[j].replace('_', ' ').title(), fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_title(f'{self.column_names[i]} vs {self.column_names[j]}', fontsize=10)
        
        plt.suptitle('Pares de Atributos Agrupados por Clases', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('pairplots.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("   ✅ Gráfica guardada como 'pairplots.png'")

# ============================================
# 2. CLASE DE MÉTRICAS DE DISTANCIA
# ============================================
class DistanceMetrics:
    """Implementación de diferentes métricas de distancia"""
    
    @staticmethod
    def euclidean(x1, x2):
        """Distancia Euclidiana: √(Σ(xi - yi)²)"""
        return np.sqrt(np.sum((x1 - x2) ** 2, axis=1))
    
    @staticmethod
    def manhattan(x1, x2):
        """Distancia Manhattan: Σ|xi - yi|"""
        return np.sum(np.abs(x1 - x2), axis=1)
    
    @staticmethod
    def chebyshev(x1, x2):
        """Distancia Chebyshev: max|xi - yi|"""
        return np.max(np.abs(x1 - x2), axis=1)
    
    @staticmethod
    def cosine(x1, x2):
        """Distancia Coseno: 1 - cos(θ)"""
        dot_product = np.sum(x1 * x2, axis=1)
        norm_x1 = np.sqrt(np.sum(x1 ** 2, axis=1))
        norm_x2 = np.sqrt(np.sum(x2 ** 2))
        similarity = dot_product / (norm_x1 * norm_x2 + 1e-10)
        return 1 - similarity
    
    @staticmethod
    def canberra(x1, x2):
        """Distancia Canberra: Σ(|xi - yi| / (|xi| + |yi|))"""
        numerator = np.abs(x1 - x2)
        denominator = np.abs(x1) + np.abs(x2) + 1e-10
        return np.sum(numerator / denominator, axis=1)
    
    @staticmethod
    def braycurtis(x1, x2):
        """Distancia Bray-Curtis: Σ|xi - yi| / Σ|xi + yi|"""
        numerator = np.sum(np.abs(x1 - x2), axis=1)
        denominator = np.sum(np.abs(x1 + x2), axis=1) + 1e-10
        return numerator / denominator
    
    @classmethod
    def get_distance(cls, name):
        """Retorna la función de distancia según el nombre"""
        distances = {
            'euclidean': cls.euclidean,
            'manhattan': cls.manhattan,
            'chebyshev': cls.chebyshev,
            'cosine': cls.cosine,
            'canberra': cls.canberra,
            'braycurtis': cls.braycurtis
        }
        return distances.get(name.lower(), cls.euclidean)

# ============================================
# 3. CLASE DE CLASIFICADORES
# ============================================
class Classifiers:
    """Implementación de clasificadores desde cero"""
    
    def __init__(self):
        self.X_train = None
        self.y_train = None
        self.classes = None
        
    def fit(self, X, y):
        """Almacena datos de entrenamiento"""
        self.X_train = X
        self.y_train = y
        self.classes = np.unique(y)
    
    def euclidean_classifier(self, X_test, distance_func='euclidean'):
        """
        Clasificador Euclidiano
        Clasifica basado en la distancia mínima a la media de cada clase
        """
        dist_func = DistanceMetrics.get_distance(distance_func)
        predictions = []
        
        # Calcular media de cada clase
        class_means = {}
        for cls in self.classes:
            class_means[cls] = np.mean(self.X_train[self.y_train == cls], axis=0)
        
        # Clasificar cada muestra
        for x in X_test:
            distances = []
            for cls, mean in class_means.items():
                dist = dist_func(x.reshape(1, -1), mean.reshape(1, -1))[0]
                distances.append((dist, cls))
            
            predictions.append(min(distances)[1])
        
        return np.array(predictions)
    
    def knn_classifier(self, X_test, k=1, distance_func='euclidean'):
        """
        Clasificador K-Nearest Neighbors
        Clasifica basado en los k vecinos más cercanos
        """
        dist_func = DistanceMetrics.get_distance(distance_func)
        predictions = []
        
        for x_test in X_test:
            distances = []
            # Calcular distancia a todos los puntos de entrenamiento
            for i, x_train in enumerate(self.X_train):
                dist = dist_func(x_test.reshape(1, -1), x_train.reshape(1, -1))[0]
                distances.append((dist, self.y_train[i]))
            
            # Ordenar por distancia
            distances.sort(key=lambda x: x[0])
            k_nearest = distances[:k]
            
            # Votación mayoritaria
            k_labels = [label for _, label in k_nearest]
            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)
        
        return np.array(predictions)

# ============================================
# 4. CLASE DE MÉTODOS DE VALIDACIÓN
# ============================================
class ValidationMethods:
    """Implementación de métodos de validación"""
    
    def __init__(self, classifiers):
        self.classifiers = classifiers
        
    def accuracy(self, y_true, y_pred):
        """Calcula la precisión (accuracy)"""
        return np.mean(y_true == y_pred)
    
    def leave_one_out(self, X, y, classifier_name, k=1, distance='euclidean'):
        """
        Validación Leave-One-Out
        Usa n-1 muestras para entrenar y 1 para probar, n veces
        """
        n = len(X)
        predictions = np.zeros(n)
        
        print(f"   Ejecutando Leave-One-Out ({n} iteraciones)...", end=' ')
        for i in range(n):
            # Separar muestra i para prueba
            X_train = np.delete(X, i, axis=0)
            y_train = np.delete(y, i)
            X_test = X[i].reshape(1, -1)
            
            # Entrenar y predecir
            self.classifiers.fit(X_train, y_train)
            
            if classifier_name == 'euclidean':
                pred = self.classifiers.euclidean_classifier(X_test, distance)
            else:
                pred = self.classifiers.knn_classifier(X_test, k, distance)
            
            predictions[i] = pred[0]
            
            # Mostrar progreso
            if (i+1) % 30 == 0:
                print(f"{i+1}/{n}...", end=' ')
        
        print("✓")
        return self.accuracy(y, predictions)
    
    def k_fold_cv(self, X, y, classifier_name, k_folds=10, k=1, distance='euclidean'):
        """
        Validación Cruzada K-Fold
        Divide datos en k partes, usa k-1 para entrenar y 1 para probar
        """
        n = len(X)
        indices = np.random.permutation(n)
        fold_size = n // k_folds
        accuracies = []
        
        print(f"   Ejecutando {k_folds}-Fold Cross-Validation...", end=' ')
        for fold in range(k_folds):
            # Definir índices de prueba
            start = fold * fold_size
            end = (fold + 1) * fold_size if fold < k_folds - 1 else n
            
            test_idx = indices[start:end]
            train_idx = np.concatenate([indices[:start], indices[end:]])
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Entrenar y predecir
            self.classifiers.fit(X_train, y_train)
            
            if classifier_name == 'euclidean':
                predictions = self.classifiers.euclidean_classifier(X_test, distance)
            else:
                predictions = self.classifiers.knn_classifier(X_test, k, distance)
            
            accuracies.append(self.accuracy(y_test, predictions))
        
        print("✓")
        return np.mean(accuracies), np.std(accuracies)
    
    def hold_out(self, X, y, classifier_name, train_ratio=0.7, k=1, 
                 distance='euclidean', n_iterations=10):
        """
        Validación Hold-Out 70/30
        Divide aleatoriamente en 70% entrenamiento y 30% prueba
        """
        accuracies = []
        n = len(X)
        train_size = int(n * train_ratio)
        
        print(f"   Ejecutando Hold-Out 70/30 ({n_iterations} iteraciones)...", end=' ')
        for _ in range(n_iterations):
            indices = np.random.permutation(n)
            train_idx = indices[:train_size]
            test_idx = indices[train_size:]
            
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            self.classifiers.fit(X_train, y_train)
            
            if classifier_name == 'euclidean':
                predictions = self.classifiers.euclidean_classifier(X_test, distance)
            else:
                predictions = self.classifiers.knn_classifier(X_test, k, distance)
            
            accuracies.append(self.accuracy(y_test, predictions))
        
        print("✓")
        return np.mean(accuracies), np.std(accuracies)

# ============================================
# 5. FUNCIÓN PRINCIPAL
# ============================================
def main():
    """Función principal que ejecuta todo el proyecto"""
    
    print("\n" + "="*70)
    print("🎓 PROYECTO DE CLASIFICACIÓN - IMPLEMENTACIÓN DESDE CERO")
    print("="*70)
    print("Dataset: Iris (UCI Machine Learning Repository)")
    print("Clasificadores: Euclidiano, 1NN, KNN (K=3,5,7,9,11)")
    print("Distancias: Euclidiana, Manhattan, Chebyshev, Coseno, Canberra, Bray-Curtis")
    print("="*70)
    
    # 1. Cargar dataset
    loader = DatasetLoader()
    X, y = loader.load_data()
    
    # 2. Realizar EDA
    class_dist = loader.perform_eda()
    
    # 3. Generar gráficas
    loader.plot_pairplots()
    
    # 4. Configurar clasificadores y validación
    classifiers = Classifiers()
    validator = ValidationMethods(classifiers)
    
    # 5. Definir parámetros de experimentación
    distances = ['euclidean', 'manhattan', 'chebyshev', 'cosine', 'canberra', 'braycurtis']
    k_values = [1, 3, 5, 7, 9, 11]  # K=1 es 1NN
    
    # 6. Ejecutar experimentos
    print("\n" + "="*70)
    print("🧪 EJECUTANDO EXPERIMENTOS DE CLASIFICACIÓN")
    print("="*70)
    
    results = []
    total_experimentos = len(distances) * len(k_values) * 3  # 3 métodos de validación
    experimento_actual = 0
    
    for distance in distances:
        print(f"\n{'='*50}")
        print(f"📍 Distancia: {distance.upper()}")
        print(f"{'='*50}")
        
        for k in k_values:
            classifier_name = 'knn'
            print(f"\n🔍 K = {k}:")
            
            # Leave-One-Out
            experimento_actual += 1
            print(f"   [{experimento_actual}/{total_experimentos}]", end='')
            loo_acc = validator.leave_one_out(X, y, classifier_name, k=k, distance=distance)
            results.append({
                'Distancia': distance, 'K': k, 'Validación': 'Leave-One-Out',
                'Accuracy': loo_acc, 'Std': 0
            })
            
            # 10-Fold Cross-Validation
            experimento_actual += 1
            print(f"   [{experimento_actual}/{total_experimentos}]", end='')
            cv_mean, cv_std = validator.k_fold_cv(X, y, classifier_name, 
                                                  k_folds=10, k=k, distance=distance)
            results.append({
                'Distancia': distance, 'K': k, 'Validación': '10-Fold CV',
                'Accuracy': cv_mean, 'Std': cv_std
            })
            
            # Hold-Out 70/30
            experimento_actual += 1
            print(f"   [{experimento_actual}/{total_experimentos}]", end='')
            ho_mean, ho_std = validator.hold_out(X, y, classifier_name, 
                                                train_ratio=0.7, k=k, distance=distance)
            results.append({
                'Distancia': distance, 'K': k, 'Validación': 'Hold-Out 70/30',
                'Accuracy': ho_mean, 'Std': ho_std
            })
    
    # También probar clasificador Euclidiano
    print(f"\n{'='*50}")
    print("📍 Clasificador Euclidiano (basado en medias)")
    print(f"{'='*50}")
    
    for distance in distances:
        print(f"\n   Distancia: {distance.upper()}")
        
        # Leave-One-Out
        experimento_actual += 1
        print(f"   [{experimento_actual}/{total_experimentos + len(distances)*3}]", end='')
        loo_acc = validator.leave_one_out(X, y, 'euclidean', distance=distance)
        results.append({
            'Distancia': distance, 'K': 'Euclid', 'Validación': 'Leave-One-Out',
            'Accuracy': loo_acc, 'Std': 0
        })
        
        # 10-Fold CV
        experimento_actual += 1
        print(f"   [{experimento_actual}/{total_experimentos + len(distances)*3}]", end='')
        cv_mean, cv_std = validator.k_fold_cv(X, y, 'euclidean', 
                                              k_folds=10, distance=distance)
        results.append({
            'Distancia': distance, 'K': 'Euclid', 'Validación': '10-Fold CV',
            'Accuracy': cv_mean, 'Std': cv_std
        })
        
        # Hold-Out
        experimento_actual += 1
        print(f"   [{experimento_actual}/{total_experimentos + len(distances)*3}]", end='')
        ho_mean, ho_std = validator.hold_out(X, y, 'euclidean', 
                                            train_ratio=0.7, distance=distance)
        results.append({
            'Distancia': distance, 'K': 'Euclid', 'Validación': 'Hold-Out 70/30',
            'Accuracy': ho_mean, 'Std': ho_std
        })
    
    # 7. Crear tabla comparativa
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*70)
    print("📊 TABLA COMPARATIVA DE RESULTADOS")
    print("="*70)
    
    # Crear tabla pivote para mejor visualización
    pivot_table = results_df.pivot_table(
        values='Accuracy',
        index=['Distancia', 'K'],
        columns='Validación',
        aggfunc='first'
    )
    
    print("\nAccuracy por clasificador, distancia y método de validación:")
    print("-" * 70)
    print(pivot_table.round(4))
    
    # 8. Mostrar resumen de mejores resultados
    print("\n" + "="*70)
    print("🏆 MEJORES RESULTADOS")
    print("="*70)
    
    best_results = results_df.loc[results_df.groupby('Validación')['Accuracy'].idxmax()]
    for _, row in best_results.iterrows():
        print(f"   {row['Validación']:<20} {row['Accuracy']:.4f} "
              f"(Distancia: {row['Distancia']}, K: {row['K']})")
    
    # 9. Guardar resultados
    results_df.to_csv('resultados_clasificacion.csv', index=False)
    print("\n✅ Resultados guardados en 'resultados_clasificacion.csv'")
    
    # 10. Generar gráficas de resultados
    plot_final_results(results_df)
    
    return results_df

def plot_final_results(results_df):
    """Genera gráficas comparativas finales"""
    print("\n📈 Generando gráficas comparativas finales...")
    
    # Filtrar solo KNN
    knn_results = results_df[results_df['K'] != 'Euclid'].copy()
    knn_results['K'] = knn_results['K'].astype(int)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    distances = knn_results['Distancia'].unique()
    validation_methods = knn_results['Validación'].unique()
    markers = ['o', 's', 'D']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, dist in enumerate(distances):
        if idx < 6:
            ax = axes[idx]
            dist_data = knn_results[knn_results['Distancia'] == dist]
            
            for method_idx, method in enumerate(validation_methods):
                method_data = dist_data[dist_data['Validación'] == method]
                method_data = method_data.sort_values('K')
                
                ax.plot(method_data['K'], method_data['Accuracy'], 
                       marker=markers[method_idx], color=colors[method_idx],
                       label=method, linewidth=2, markersize=8)
            
            ax.set_title(f'{dist.capitalize()}', fontsize=14, fontweight='bold')
            ax.set_xlabel('K', fontsize=12)
            ax.set_ylabel('Accuracy', fontsize=12)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_ylim([0.85, 1.0])
            ax.set_xticks([1, 3, 5, 7, 9, 11])
    
    plt.suptitle('Comparación de Accuracy por Distancia, K y Método de Validación', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('resultados_comparativos.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("   ✅ Gráfica guardada como 'resultados_comparativos.png'")

# ============================================
# 6. PUNTO DE ENTRADA
# ============================================
if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     PROYECTO DE CLASIFICACIÓN - MACHINE LEARNING            ║
    ║     Dataset: Iris                                           ║
    ║     Implementación desde cero (sin scikit-learn)           ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    try:
        results = main()
        print("\n✨ ¡Ejecución completada exitosamente!")
    except Exception as e:
        print(f"\n❌ Error durante la ejecución: {str(e)}")
        import traceback
        traceback.print_exc()