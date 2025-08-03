library(tidyverse)
library(jsonlite)
library(tm)
library(glmnet)
library(jiebaR)
library(dplyr)
library(wordcloud2)
library(topicmodels)
library(slam)
library(cluster)
library(ggplot2)
#importing data
setwd("C:/Users/gisele/Desktop/Introduction to Data Science")
json <- readLines("News_Category_Dataset_v3.json") %>%
  paste(collapse = "") %>%
  gsub("\\}\\{", "},{", .) %>% #ensure the data separte by "}{"
  paste("[",., "]", sep = "") 
raw_df <- fromJSON(json) #wrapping the json data to dataframe

length(unique(raw_df$category))

sum(is.na(raw_df))
#######WORDCLOUD OF TOP 3 CATEGORIES########################################
politics_df <- raw_df %>% filter(category == "POLITICS")
politics_corpus <- Corpus(VectorSource(politics_df$headline)) #convert into corpus
#data cleaning
custom_stops <- read_lines("stopwords_list.txt")
politics_corpus_clean <- politics_corpus %>%
  tm_map(tolower) %>% tm_map(stripWhitespace) %>% tm_map(removePunctuation) %>%
  tm_map(removeWords, c(stopwords('en'), custom_stops)) %>% tm_map(stemDocument)

politics_tokens <- Boost_tokenizer(politics_corpus_clean)#class: character
politics_tokens <- removePunctuation(politics_tokens) #clean again
# word frequency
politics_wordfreqs <- jiebaR::freq(politics_tokens)
politics_wordfreqs <- dplyr::arrange(politics_wordfreqs, -freq)#sort
politics_wordfreqs[1:200,]
wordcloud2(politics_wordfreqs[1:50,], size = 0.5, 
           fontFamily = 'Segoe UI',
           fontWeight = 'bold',
           color = 'random-dark',
           backgroundColor = "white",
           minRotation = -pi/4,
           maxRotation = pi/4,
           rotateRatio = 0.4)#wordcloud
##########################################################################
wellness_df <- raw_df %>% filter(category == "WELLNESS")
wellness_corpus <- Corpus(VectorSource(wellness_df$headline)) #convert into corpus

#data cleaning
wellness_corpus_clean <- wellness_corpus %>%
  tm_map(tolower) %>% tm_map(stripWhitespace) %>% tm_map(removePunctuation) %>% 
  tm_map(removeWords, c(stopwords('en'), custom_stops)) %>% tm_map(stemDocument)

wellness_tokens <- Boost_tokenizer(wellness_corpus_clean)#class: character
wellness_tokens <- removePunctuation(wellness_tokens) #clean again

# word frequency
wellness_wordfreqs <- jiebaR::freq(wellness_tokens)
wellness_wordfreqs <- dplyr::arrange(wellness_wordfreqs, -freq)#sort
wordcloud2(wellness_wordfreqs[1:50,], size = 0.5, 
           fontFamily = 'Segoe UI',
           fontWeight = 'bold',
           color = 'random-dark',
           backgroundColor = "white",
           minRotation = -pi/4,
           maxRotation = pi/4,
           rotateRatio = 0.4)
##################################################################################
entertainment_df <- raw_df %>% filter(category == "ENTERTAINMENT")
entertainment_corpus <- Corpus(VectorSource(entertainment_df$headline)) #convert into corpus

#data cleaning
entertainment_corpus_clean <- entertainment_corpus %>%
  tm_map(tolower) %>% tm_map(stripWhitespace) %>% tm_map(removePunctuation) %>% 
  tm_map(removeWords, c(stopwords('en'), custom_stops)) %>% tm_map(stemDocument)

entertainment_tokens <- Boost_tokenizer(entertainment_corpus_clean)#class: character
entertainment_tokens <- removePunctuation(entertainment_tokens) #clean again

# word frequency
entertainment_wordfreqs <- jiebaR::freq(entertainment_tokens)
entertainment_wordfreqs <- dplyr::arrange(entertainment_wordfreqs, -freq)#sort
wordcloud2(entertainment_wordfreqs[1:50,], size = 0.5, 
           fontFamily = 'Segoe UI',
           fontWeight = 'bold',
           color = 'random-dark',
           backgroundColor = "white",
           minRotation = -pi/4,
           maxRotation = pi/4,
           rotateRatio = 0.4)
####################################################################################
####################################################################################
#News Category Dataset
csv <-read_csv("MN-DS-news-classification.csv")
csv_corpus<-Corpus(VectorSource(csv$title))

custom_stops <- read_lines("stopwords_list.txt")

csv_corpus_clean <- csv_corpus %>%
  tm_map(tolower) %>% tm_map(stripWhitespace) %>% tm_map(removePunctuation) %>%
  tm_map(removeWords, c(stopwords('en'), custom_stops)) %>% tm_map(stemDocument)

csv_tokens <- Boost_tokenizer(csv_corpus_clean)
csv_tokens <- gsub("[^[:alpha:]]", "", csv_tokens) #remove 

csv_dtm <- DocumentTermMatrix(csv_tokens)# class: Document-Term Matrix

empty_docs <- slam::row_sums(csv_dtm) > 0 

csv_dtm_clean <- csv_dtm[empty_docs, ] #dele empty doc

#clustering
#data cleaning
corpus2_cate<-Corpus(VectorSource(raw_df$category))
corpus2_cate_clean <- tm_map(corpus2_cate, content_transformer(tolower))  
corpus2_cate_clean <- tm_map(corpus2_cate_clean, removePunctuation)      
corpus2_cate_clean <- tm_map(corpus2_cate_clean, removeWords, c(stopwords("en"), custom_stops)) 
corpus2_cate_clean <- tm_map(corpus2_cate_clean, stripWhitespace)
dtm2_cate<-DocumentTermMatrix(corpus2_cate_clean)

wcss <- c()
for (i in 1:10) {
  kmodel <- kmeans(as.matrix(dtm2_cate), centers = i, nstart = 5)
  wcss[i] <- kmodel$tot.withinss
}
plot(1:10, wcss, type = "b", xlab = "Number of Clusters", ylab = "WCSS")

k <- kmeans(as.matrix(dtm2_cate), centers = 8,nstart = 20)
summary(k)

#cluster_labels <- k$cluster

#pca <- prcomp(as.matrix(dtm2_cate), scale. = TRUE)
#pca_data <- data.frame(pca$x)

#ggplot(pca_data, aes(PC1, PC2, color = factor(cluster_labels))) +
# geom_point() +
# labs(title = "K-means Clustering of categories of News from HuffPost")

#LDA model
csv_dtm_clean <- csv_dtm_clean[slam::row_sums(csv_dtm_clean) > 0, ]
lda <- LDA(csv_dtm_clean, k = 8, control = list(seed = 1234))
terms(lda, 10)#topic



