import streamlit as st
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql.functions import when

# Initialize Spark
spark = SparkSession.builder.getOrCreate()

st.title("🔐 Intrusion Detection System (IDS)")
st.write("Supervised Binary Classification using Random Forest")

# Load trained model
model = PipelineModel.load("ids_model")

# Upload CSV file
uploaded_file = st.file_uploader("Upload KDD-format CSV file", type=["csv"])

if uploaded_file is not None:
    # Read uploaded file
    df = spark.read.csv(uploaded_file, inferSchema=True, header=False)

    # Assign column names (same 41 columns)
    columns = [
        'duration','protocol_type','service','flag','src_bytes','dst_bytes',
        'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
        'num_compromised','root_shell','su_attempted','num_root',
        'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
        'is_host_login','is_guest_login','count','srv_count','serror_rate',
        'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
        'diff_srv_rate','srv_diff_host_rate','dst_host_count','dst_host_srv_count',
        'dst_host_same_srv_rate','dst_host_diff_srv_rate',
        'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
        'dst_host_serror_rate','dst_host_srv_serror_rate',
        'dst_host_rerror_rate','dst_host_srv_rerror_rate','label'
    ]

    df = df.toDF(*columns)

    # Convert labels (if present)
    df = df.withColumn(
        "label",
        when(df.label == "normal.", 0).otherwise(1)
    )

    # Run prediction
    predictions = model.transform(df)

    st.success("Prediction completed!")

    # Show sample predictions
    st.write("Sample Predictions:")
    st.dataframe(predictions.select("prediction").limit(10).toPandas())

    # Show counts
    st.write("Prediction Summary:")
    st.dataframe(
        predictions.groupBy("prediction").count().toPandas()
    )

